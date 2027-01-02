"""
Agent is the ergonomic, user-facing API. Underneath, it's a single
implicit Engine node that runs a "call the LLM, execute whatever tools
it asks for, feed results back, repeat" loop until the model produces
a final answer with no more tool calls.

Design choice worth being explicit about: this loop lives INSIDE one
Node's run() call, not spread across multiple graph nodes. That means
from the Engine's perspective, an entire multi-tool-call conversation
turn is one "step" — checkpointed once it's done, not after every
individual tool call within the turn. Tradeoff: simpler mental model
and fewer checkpoint writes, at the cost of slightly coarser resume
granularity (if the process dies mid-turn, you replay that turn, not
resume from the middle of it). For approval-gated tools this doesn't
matter — ApprovalRequired still propagates out and pauses the run
exactly as before, since it's a real exception, not swallowed by the
loop.
"""

from __future__ import annotations

import asyncio
import inspect
import uuid
from typing import Any, Callable, cast
from dataclasses import asdict, dataclass

from kestrion.core.engine import Engine
from kestrion.core.subscriptions import EventFilter, EventHandler
from kestrion.core.types import AgentState, CheckpointStore, Event, EventType, NodeResult, RunStatus, TelemetryProvider, Tool, ToolResult, ToolSpec
from kestrion.agent.registry import ToolRegistry
from kestrion.core.errors import (
    ApprovalRequired,
    CheckpointNotFoundError,
    HandoffCompleted,
    InvalidRunStatusError,
    InvalidStoreURLError,
    InvalidToolApprovalError,
)
from kestrion.llm.base import (
    LLMProvider,
    LLMResponse,
    Message,
    ToolCallRequest,
    ContentBlock,
    TextBlock,
    ImageBlock,
)
from kestrion.store.episodic_memory import EpisodicMemoryStore


def _message_to_dict(m: Message) -> dict:
    """
    dataclasses.asdict() handles the nested ToolCallRequest list
    correctly (plain __dict__ does not — it only goes one level deep,
    leaving ToolCallRequest objects unconverted and therefore not
    JSON-serializable when the engine checkpoints state.scratch).
    """
    return asdict(m)


def _message_from_dict(d: dict) -> Message:
    tool_calls = [ToolCallRequest(**tc) for tc in d.get("tool_calls", [])]
    
    raw_content = d.get("content")
    if isinstance(raw_content, list):
        content: list[ContentBlock] = []
        for block in raw_content:
            if isinstance(block, ContentBlock):
                content.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    content.append(TextBlock(text=block.get("text", "")))
                elif block.get("type") == "image":
                    content.append(ImageBlock(data=block.get("data", ""), media_type=block.get("media_type", "image/jpeg")))
                else:
                    content.append(TextBlock(text=str(block)))
            else:
                content.append(TextBlock(text=str(block)))
    elif isinstance(raw_content, dict):
        if raw_content.get("type") == "image":
            content = [ImageBlock(data=raw_content.get("data", ""), media_type=raw_content.get("media_type", "image/jpeg"))]
        else:
            content = [TextBlock(text=str(raw_content))]
    elif isinstance(raw_content, ContentBlock):
        content = [raw_content]
    else:
        content = raw_content  # type: ignore[assignment]

    return Message(
        role=d["role"],
        content=content,
        tool_call_id=d.get("tool_call_id"),
        tool_calls=tool_calls,
    )


@dataclass
class RunResult:
    """What Agent.run()/.resume() hands back — a thin, friendly view over AgentState."""
    run_id: str
    status: RunStatus
    output: Any | None          # the model's final text or structured answer, if the run completed
    state: AgentState           # full state, for anyone who needs scratch/history/cost


def _store_from_url(url: str):
    """
    Parses a store= string into a concrete CheckpointStore.
    """
    if url.startswith("sqlite:///"):
        path = url[len("sqlite:///"):]
        from kestrion.store.sqlite_store import SQLiteCheckpointStore
        return SQLiteCheckpointStore(path=path)
    if url.startswith("postgres://") or url.startswith("postgresql://"):
        from kestrion.store.postgres_store import PostgresCheckpointStore
        return PostgresCheckpointStore(dsn=url)
    raise InvalidStoreURLError(
        f"Unsupported store URL scheme: {url!r}. Supported: sqlite:///, postgres://, postgresql://"
    )


class _AgentLoopNode:
    """
    The single implicit node every Agent run uses. Holds a reference to
    the owning Agent so it can reach the LLM provider and tool registry.
    """

    name = "agent_loop"

    def __init__(self, agent: "Agent"):
        self._agent = agent
        from kestrion.core.nodes import SummarizationNode
        self.summarizer = SummarizationNode(
            provider=agent._provider,
            max_history_turns=agent.max_history_turns,
            max_history_tokens=agent.max_history_tokens,
            keep_turns=agent.keep_turns,
            system_prompt=agent.system_prompt
        )

    async def run(self, state: AgentState) -> NodeResult:
        agent = self._agent
        # Conversation history is rebuilt from state.scratch each turn —
        # state is the only thing that survives a resume, so it must be
        # the sole source of truth for what's been said so far.
        messages: list[Message] = [
            _message_from_dict(m) for m in state.scratch.get("_messages", [])
        ]

        while True:
            # Check and run compaction if needed
            res = await self.summarizer.run(state)
            if res.events or res.state_updates:
                state.scratch.update(res.state_updates)
                for evt in res.events:
                    await agent._engine.record_event(state, evt)
                # Re-sync local messages from state.scratch after compaction
                messages = [
                    _message_from_dict(m) for m in state.scratch.get("_messages", [])
                ]

            # Determine which tools to expose to the LLM
            exposed_tools = [t.spec for t in agent._tools.values()]
            if agent.tool_registry:
                exposed_tools.append(agent._find_and_load_tool.spec)
                active_dynamic = state.scratch.get("_active_dynamic_tools", [])
                for name in active_dynamic:
                    if name in agent.tool_registry._tools:
                        exposed_tools.append(agent.tool_registry._tools[name].spec)

            complete_kwargs: dict[str, Any] = {
                "messages": messages,
                "tools": exposed_tools,
                "system": state.scratch.get("system_prompt", agent.system_prompt),
            }
            sig = inspect.signature(agent._provider.complete)
            if "output_schema" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                complete_kwargs["output_schema"] = getattr(agent, "output_schema", None)

            response: LLMResponse = await agent._provider.complete(**complete_kwargs)  # type: ignore[arg-type]

            # Emitted immediately, not batched into the eventual NodeResult.
            # Reason: if a gated tool call later in this same turn raises
            # ApprovalRequired, node.run() exits via exception and never
            # returns a NodeResult at all — anything batched would be
            # silently lost. engine.record_llm_call durably appends the
            # event before that can happen.
            llm_event = Event.create(
                run_id=state.run_id,
                type=EventType.LLM_CALL_COMPLETED,
                payload={
                    "stop_reason": response.stop_reason,
                    "text": response.text,
                    "tool_calls": [tc.__dict__ for tc in response.tool_calls]
                },
                node=self.name,
                tokens_in=response.tokens_in,
                tokens_out=response.tokens_out,
                cost_usd=response.cost_usd,
            )
            await agent._engine.record_event(state, llm_event)

            assistant_msg = Message(role="assistant", content=response.text, tool_calls=response.tool_calls)
            messages.append(assistant_msg)

            if not response.tool_calls:
                # Model is done — no more tools to call. Persist the full
                # conversation back into scratch and end the run.
                final_output = response.text
                if getattr(agent, "output_schema", None) is not None:
                    from kestrion.llm.structured import parse_structured_output
                    final_output = parse_structured_output(response.text, agent.output_schema)
                return NodeResult(
                    next_node=None,
                    state_updates={
                        "_messages": [_message_to_dict(m) for m in messages],
                        "final_output": final_output,
                    },
                )

            # Multiple tool calls in one turn run CONCURRENTLY, not one at
            # a time — but only after every gated call in the batch has
            # been pre-checked for approval via the SAME check_approval
            # method call_tool uses internally (no duplicated gating
            # logic to drift out of sync). This two-phase design (check
            # everything, THEN dispatch everything) guarantees a batch is
            # either fully run or cleanly paused with nothing partially
            # executed — never "2 of 3 tools already ran, then we paused
            # on the 3rd." This is safe because call_tool's gating check
            # happens strictly before any side effect (before
            # TOOL_CALL_STARTED is even emitted) — raising here is
            # equivalent to raising inside call_tool itself, just earlier
            # and for the whole batch at once.
            for call in response.tool_calls:
                if call.name in agent._tools:
                    agent._engine.check_approval(state, call.name, call.arguments)
                # unknown tool names are left for call_tool to raise its
                # own KeyError on, same as before this feature existed

            # All gates clear — dispatch every call in this turn
            # concurrently. asyncio.gather (default, no
            # return_exceptions) means a real exception from one call
            # still propagates immediately, same fail-fast behavior as
            # the old sequential loop had — we're not silently swallowing
            # failures just because calls are now concurrent.
            call_kwargs_list = []
            for call in response.tool_calls:
                kwargs = dict(call.arguments)
                kwargs["_tool_call_id"] = call.id
                if isinstance(agent._tools.get(call.name), HandoffTool):
                    # HandoffTool needs the CALLER's full conversation,
                    # not whatever arguments the model happened to pass —
                    # inject it here rather than asking the model to
                    # somehow produce the entire message history itself.
                    kwargs["_handoff_messages"] = [_message_to_dict(m) for m in messages]
                call_kwargs_list.append(kwargs)

            try:
                results = await asyncio.gather(
                    *[
                        agent._engine.call_tool(state, call.name, **kwargs)
                        for call, kwargs in zip(response.tool_calls, call_kwargs_list)
                    ]
                )
            except HandoffCompleted as handoff:
                # The conversation has been fully transferred — this
                # agent's run ends HERE, not by falling through to the
                # normal "no more tool calls" completion path, and
                # critically not by feeding a handoff "result" back to
                # the model as an ordinary tool message (which could
                # cause this agent to keep talking about a conversation
                # it no longer owns).
                return NodeResult(
                    next_node=None,
                    state_updates={
                        "_messages": [_message_to_dict(m) for m in messages],
                        "final_output": (
                            f"Handed off to another agent (run_id={handoff.target_run_id})."
                        ),
                        "_handed_off_to": handoff.target_run_id,
                    },
                )

            for call, result in zip(response.tool_calls, results):
                if isinstance(result.output, ContentBlock):
                    tool_content: str | list[ContentBlock] = [result.output]
                elif isinstance(result.output, list):
                    tool_content = result.output
                else:
                    tool_content = str(result.output)
                messages.append(
                    Message(role="tool", tool_call_id=call.id, content=tool_content)
                )

            # Persist progress before looping again, so a crash mid-loop
            # (after some tool calls but before the model's next reply)
            # doesn't lose the tool results already gathered. The Engine
            # checkpoints after this node returns either way, but storing
            # the in-progress message list in scratch here means even a
            # raised ApprovalRequired carries the latest messages with it.
            state.scratch["_messages"] = [_message_to_dict(m) for m in messages]


class SubAgentTool(Tool):
    """
    Wraps an Agent so it satisfies the Tool contract — making "one agent
    calls another agent" require zero new engine machinery. From the
    parent Engine's perspective, calling a sub-agent looks exactly like
    calling any other tool.

    Design decisions worth being explicit about:

    1. The sub-agent's run gets its OWN run_id and checkpoint history in
       the same store, not nested inside the parent's event log. This
       means the sub-agent's run is independently resumable — if the
       parent crashes after the sub-agent already completed, that work
       isn't redone. Sharing the same store (rather than a separate one)
       is what makes resume() work for it using the exact same mechanism
       as any top-level run.

    2. If the sub-agent's run pauses on WAITING_ON_HUMAN, that must
       propagate to the PARENT, not be silently swallowed as if the
       sub-agent just "returned" a paused status as a normal result. This
       is handled by re-raising ApprovalRequired in the parent's context,
       tagged with a synthetic role name carrying the sub-agent's run_id
       (sub_agent:<run_id>) so whoever resolves the parent's pending
       approval knows exactly which sub-agent run needs resuming
       separately. This reuses the existing missing_roles mechanism
       unchanged — no new pause/resume concept was needed.
    """

    def __init__(self, sub_agent: "Agent", name: str, description: str):
        self._sub_agent = sub_agent
        self.spec = ToolSpec(
            name=name,
            description=description,
            parameters={
                "type": "object",
                "properties": {"prompt": {"type": "string"}},
                "required": ["prompt"],
            },
            requires_approval=False,
        )

    async def call(self, **kwargs) -> ToolResult:
        prompt = kwargs["prompt"]
        result = await self._sub_agent.run(prompt)

        if result.status == RunStatus.WAITING_ON_HUMAN:
            # Propagate the pause to the parent. The parent's Engine
            # catches this exactly like any other ApprovalRequired —
            # parent pauses too, parent's _pending_approval will show
            # missing_roles=["sub_agent:<run_id>"], which is the signal
            # for "go resume THIS sub-agent run separately, then resume
            # the parent."
            raise ApprovalRequired(
                tool_name=self.spec.name,
                kwargs=kwargs,
                missing_roles=[f"sub_agent:{result.run_id}"],
            )

        if result.status == RunStatus.FAILED:
            return ToolResult(
                tool_name=self.spec.name,
                output=None,
                error=f"Sub-agent run {result.run_id} failed",
            )

        if result.status == RunStatus.EXPIRED:
            return ToolResult(
                tool_name=self.spec.name,
                output=None,
                error=f"Sub-agent run {result.run_id} expired waiting for approval",
            )

        return ToolResult(tool_name=self.spec.name, output=result.output)





class HandoffTool(Tool):
    """
    Wraps an Agent as a handoff target. Unlike SubAgentTool (delegation —
    the parent stays in control and gets an answer back), calling a
    HandoffTool transfers the ENTIRE conversation to the target agent,
    which takes over completely. The calling agent's run ends as soon as
    the handoff happens; it never resumes control of this conversation.

    Design decisions, made deliberately rather than by default:

    1. The target agent gets its OWN run_id, not the caller's. This was
       chosen over "same run_id continues" specifically to avoid a real
       correctness risk: if the same run_id were reused, the target
       agent's tool calls would be checked against
       scratch["_approved_tools"] entries that may have been recorded
       for the ORIGINAL agent's differently-scoped tools — a same-named
       tool on the target agent could be incorrectly treated as
       pre-approved. Separate run_ids keep approval scoping correct,
       same reasoning that already justified separate run_ids for
       sub-agents.

    2. The full message history transfers via Agent.run_with_history(),
       not just a summary or a fresh prompt — the target agent needs to
       see everything that already happened to handle the conversation
       coherently.

    3. The two runs are linked via scratch, not by sharing an identity —
       the caller's final state records target_run_id under
       "_handed_off_to", so anyone tracking the conversation across the
       handoff boundary can follow the link without the engine needing
       any special "this is actually one logical conversation" concept.
    """

    def __init__(self, target_agent: "Agent", name: str, description: str):
        self._target_agent = target_agent
        self.spec = ToolSpec(
            name=name,
            description=description,
            parameters={"type": "object", "properties": {}},
            requires_approval=False,
        )

    async def call(self, **kwargs) -> ToolResult:
        # kwargs intentionally unused here — the transferred history
        # comes from the CALLER's conversation, injected by
        # _AgentLoopNode via the special _handoff_messages kwarg it
        # passes when dispatching this specific tool. See
        # _AgentLoopNode.run()'s tool-dispatch loop for where that's set.
        messages = kwargs["_handoff_messages"]
        result = await self._target_agent.run_with_history(messages)
        raise HandoffCompleted(
            target_run_id=result.run_id,
            target_status=result.status,
            target_output=result.output,
        )


class Agent:
    """
    Agent(model=..., tools=[...], store=...) — the ergonomic entry point.
    Wraps a single-node Engine running the LLM tool-calling loop above.
    
    Args:
        provider: The LLMProvider to use for this agent.
        tools: A list of Tool objects this agent can call.
        store: SQLite/Postgres URL or CheckpointStore instance to save runs.
        system_prompt: System prompt for the LLM.
        max_history_turns: If set, compacts conversation history when it exceeds this many turns.
        max_history_tokens: If set, compacts conversation history when estimated tokens exceed this.
        keep_turns: When compacting, the number of recent turns to preserve as raw messages.
    """

    def __init__(
        self,
        provider: LLMProvider,
        tools: list[Tool] | None = None,
        store: str = "sqlite:///kestrion_runs.db",
        system_prompt: str | None = None,
        max_history_turns: int | None = None,
        max_history_tokens: int | None = None,
        keep_turns: int = 4,
        telemetry: TelemetryProvider | list[TelemetryProvider] | None = None,
        tool_registry: ToolRegistry | None = None,
        output_schema: Any = None,
        memory_store: EpisodicMemoryStore | None = None,
        user_id: str | None = None,
    ):
        self._provider = provider
        
        # Initialize memory tools if memory_store and user_id are provided
        self.memory_store = memory_store
        self.user_id = user_id
        
        all_tools = list(tools or [])
        if self.memory_store and self.user_id:
            from kestrion.tools.memory_toolkit import MemoryToolkit
            mem_toolkit = MemoryToolkit(self.memory_store, self.user_id)
            all_tools.extend(mem_toolkit.tools)
            
        self._tools: dict[str, Tool] = {t.spec.name: t for t in all_tools}
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns
        self.max_history_tokens = max_history_tokens
        self.keep_turns = keep_turns
        self._store = _store_from_url(store) if isinstance(store, str) else store
        self.tool_registry = tool_registry
        self.output_schema = output_schema

        engine_tools = {**self._tools}
        if self.tool_registry:
            from kestrion.agent.decorators import tool
            @tool
            def find_and_load_tool(query: str, _state: AgentState | None = None) -> str:
                """
                Search the dynamic tool registry for tools matching the query, and load them into the agent's context for the next turn.
                """
                if _state is None:
                    return "Error: state not provided."
                if self.tool_registry is None:
                    return "Error: no tool registry configured."
                results = self.tool_registry.search(query)
                if not results:
                    return f"No tools found matching '{query}'."
                
                loaded = []
                active = _state.scratch.get("_active_dynamic_tools", [])
                for t in results:
                    if t.spec.name not in active:
                        active.append(t.spec.name)
                        loaded.append(t.spec.name)
                
                _state.scratch["_active_dynamic_tools"] = active
                if loaded:
                    return f"Successfully loaded tools: {', '.join(loaded)}. You can now use them."
                return "Matching tools were already loaded."
            
            self._find_and_load_tool = find_and_load_tool
            engine_tools[find_and_load_tool.spec.name] = find_and_load_tool
            engine_tools.update(self.tool_registry._tools)

        telemetry_provider: TelemetryProvider | None
        if isinstance(telemetry, list):
            from kestrion.observability.logging import CompositeTelemetryProvider
            telemetry_provider = CompositeTelemetryProvider(telemetry)
        else:
            telemetry_provider = telemetry

        loop_node = _AgentLoopNode(self)
        self._engine = Engine(
            nodes={"agent_loop": loop_node},
            tools=engine_tools,
            store=self._store,
            entry_node="agent_loop",
            telemetry=telemetry_provider,
        )

    async def _ensure_store_setup(self):
        if hasattr(self._store, "setup"):
            await self._store.setup()

    async def run(self, prompt: str | list[ContentBlock], run_id: str | None = None, output_schema: Any = None, **initial_scratch) -> RunResult:
        if output_schema is not None:
            self.output_schema = output_schema
            
        # We enforce exactly one system prompt message here. If the caller
        # provided one via kwargs, it overrides what we started with.
        sys_prompt = initial_scratch.get("system_prompt") or self.system_prompt
        
        if self.memory_store and self.user_id:
            recent_facts = await self.memory_store.search_facts(self.user_id, "", limit=5)
            if recent_facts:
                facts_str = "\n".join([f"- {f.content}" for f in recent_facts])
                sys_prompt = (sys_prompt or "") + f"\n\n[Long-Term Memories for this user:]\n{facts_str}"
        
        initial_scratch["system_prompt"] = sys_prompt

        initial_messages = [_message_to_dict(Message(role="user", content=prompt))]
        if sys_prompt:
            initial_messages.insert(0, _message_to_dict(Message(role="system", content=sys_prompt)))
            
        return await self.run_with_history(initial_messages, run_id=run_id, **initial_scratch)

    async def run_with_history(
        self, messages: list[dict], run_id: str | None = None, output_schema: Any = None, **initial_scratch
    ) -> RunResult:
        if output_schema is not None:
            self.output_schema = output_schema
        """
        Like run(), but seeds the new run with an existing message
        history instead of a single fresh prompt. `messages` must be a
        list of dicts in the same shape _message_to_dict produces.

        This exists specifically for handoff (see HandoffTool below): when
        agent A hands off to agent B, B needs to start with the ENTIRE
        transferred conversation, not just a new prompt — run() alone
        can't express that since it only ever wraps a single string into
        a one-message history.

        Any extra keyword arguments (e.g. ``_pipeline_task_name="researcher_a``)
        are passed through as initial scratch values, allowing callers to
        tag runs with metadata without needing a separate API.
        """
        await self._ensure_store_setup()
        run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        state = await self._engine.start(run_id=run_id, _messages=messages, **initial_scratch)
        return RunResult(
            run_id=state.run_id,
            status=state.status,
            output=state.scratch.get("final_output"),
            state=state,
        )

    async def resume(self, run_id: str) -> RunResult:
        await self._ensure_store_setup()
        state = await self._engine.resume(run_id)
        return RunResult(
            run_id=state.run_id,
            status=state.status,
            output=state.scratch.get("final_output"),
            state=state,
        )

    async def approve(
        self,
        run_id: str,
        tool: str | None = None,
        role: str = "__any__",
        and_resume: bool = True,
    ) -> "RunResult | None":
        """
        Approve a pending tool call for a paused run, then (by default)
        resume execution immediately.

        Parameters
        ----------
        run_id:
            The run ID that is currently in ``WAITING_ON_HUMAN`` status.
        tool:
            The name of the tool to approve. Defaults to whatever tool is
            currently pending in the run's state, so the simplest call
            for a single-tool approval is just::

                result = await agent.approve(run_id)

        role:
            The role granting the approval. Defaults to ``"__any__"``
            (suitable for ``requires_approval=True`` tools). For a
            multi-role chain (e.g. ``requires_approval=["engineer", "manager"]``),
            call ``approve()`` once per role::

                await agent.approve(run_id, role="engineer", and_resume=False)
                result = await agent.approve(run_id, role="manager")

        and_resume:
            If ``True`` (the default), immediately call ``resume()`` and
            return its ``RunResult`` after persisting the approval.
            If ``False``, persist the approval and return ``None`` — the
            run stays in ``WAITING_ON_HUMAN`` until all required roles
            have approved and a final ``resume()`` is triggered (either by
            a subsequent ``approve()`` with ``and_resume=True``, or by a
            direct call to ``agent.resume(run_id)``).

        Returns
        -------
        ``RunResult`` if ``and_resume=True`` (the run may be COMPLETED,
        WAITING_ON_HUMAN if more roles are still needed, or EXPIRED).
        ``None`` if ``and_resume=False``.

        Raises
        ------
        ValueError
            If the run is not found, is not in ``WAITING_ON_HUMAN`` status,
            or the supplied ``tool`` name does not match the pending tool.
        """
        await self._ensure_store_setup()
        # ── 1. Load latest checkpoint ──────────────────────────────────────
        checkpoint = await self._store.latest(run_id)
        if checkpoint is None:
            raise CheckpointNotFoundError(run_id)

        state = checkpoint.state

        # ── 2. Validate the run is actually waiting ────────────────────────
        from kestrion.core.types import RunStatus  # local to avoid circular at module level
        if state.status != RunStatus.WAITING_ON_HUMAN:
            raise InvalidRunStatusError(
                run_id,
                state.status.value,
                [RunStatus.WAITING_ON_HUMAN.value]
            )

        # ── 3. Resolve and validate the tool name ─────────────────────────
        pending = state.scratch.get("_pending_approval") or {}
        pending_tool = pending.get("tool")

        if tool is None:
            if pending_tool is None:
                raise InvalidToolApprovalError(
                    f"Run {run_id!r} has no pending tool in scratch. "
                    "Pass tool= explicitly."
                )
            tool = pending_tool
        elif pending_tool is not None and tool != pending_tool:
            raise InvalidToolApprovalError(
                f"Tool {tool!r} does not match the pending tool "
                f"{pending_tool!r} for run {run_id!r}."
            )

        # ── 4. Record approval in state (safe append, no overwrite) ───────
        self._engine.record_approval(state, tool, role=role)

        # ── 5. Emit a durable HUMAN_INTERVENTION/approval_granted event ───
        # Reusing the existing event type keeps the dashboard/trace viewer
        # working with zero schema change — the payload's "reason" field
        # distinguishes "approval_granted" from "approval_required".
        from kestrion.core.types import Event, EventType
        approval_event = Event.create(
            run_id=run_id,
            type=EventType.HUMAN_INTERVENTION,
            payload={
                "reason": "approval_granted",
                "tool": tool,
                "role": role,
            },
            node="agent_loop",
        )
        seq = await self._store.append_event(approval_event)
        state.last_event_seq = seq

        # ── 6. Persist checkpoint — approval survives a crash before resume ─
        from kestrion.core.types import Checkpoint, new_id, utcnow
        await self._store.save(Checkpoint(
            checkpoint_id=new_id("ckpt"),
            run_id=run_id,
            state=state,
            created_at=utcnow(),
            event_seq=state.last_event_seq,
        ))

        # ── 7. Optionally resume immediately ───────────────────────────────
        if and_resume:
            return await self.resume(run_id)
        return None

    async def provide_input(
        self,
        run_id: str,
        text: str,
        tool: str | None = None,
        and_resume: bool = True,
    ) -> "RunResult | None":
        """
        Provide input for a pending tool call on a paused run, then (by default)
        resume execution immediately.

        Parameters
        ----------
        run_id:
            The run ID that is currently in ``WAITING_ON_HUMAN`` status.
        text:
            The input string provided by the human.
        tool:
            The name of the tool requesting input. Defaults to whatever tool is
            currently pending in the run's state.
        and_resume:
            If ``True`` (the default), immediately call ``resume()`` and
            return its ``RunResult`` after persisting the input.
            If ``False``, persist the input and return ``None``.
        """
        await self._engine.provide_input(run_id, text, tool=tool)
        if and_resume:
            return await self.resume(run_id)
        return None

    def on(
        self, event_type: EventFilter, handler: EventHandler
    ) -> Callable[[], None]:
        """
        Subscribe a handler to this agent's engine events — the ergonomic
        spelling of ``Engine.subscribe()`` and the entry point for
        issue #8's motivating example::

            agent.on(EventType.HUMAN_INTERVENTION, notify_slack)

        Handlers fire as events are appended to this agent's runs; sync
        handlers run inline (keep them fast), async handlers are drained
        before ``run``/``resume``/``approve``/``provide_input`` return, so
        side effects like webhook deliveries are postconditions, not
        fire-and-forget. Handler exceptions are isolated — they are
        logged and never corrupt the run. See ``Engine.subscribe`` for
        the full semantics (matching, wildcards, fork behavior).

        Returns an idempotent unsubscribe callable.
        """
        return self._engine.subscribe(event_type, handler)

    def rebind(
        self,
        provider: LLMProvider | None = None,
        store: CheckpointStore | None = None,
    ) -> None:
        """
        Swap the LLM provider and/or the backing store on a constructed
        agent, in place. This is the runtime hook that replay and evals
        are built on: a golden replay rebinds a
        ``kestrion.replay.RecordedLLMProvider`` seeded from an old run's
        event log; a shadow eval rebinds the new model under test. Also
        useful for hot-swapping models without re-declaring tools.

        Rebuilding the internal loop node is the load-bearing detail:
        ``_AgentLoopNode`` (and the SummarizationNode inside it) capture
        the provider at construction time, so simply assigning
        ``agent._provider`` would leave the run loop still calling the
        old model. ``store`` swaps the engine's persistence target the
        same way, so the rebound agent's runs land in the caller's
        store (e.g. the one the original run lives in).

        Affects only new runs started after the call; it never touches
        already-persisted runs, and nothing about the swap is written to
        the event log.
        """
        if provider is not None:
            self._provider = provider
        if store is not None:
            self._store = store
            self._engine.store = store
        # Rebuild the loop node so both the run loop and the compaction
        # summarizer hold the (possibly new) provider. Agent always wires
        # a plain dict into Engine.nodes, so the indexed assignment is
        # safe despite Engine's Mapping-typed view.
        cast(dict[str, Any], self._engine.nodes)["agent_loop"] = _AgentLoopNode(self)

    def as_tool(self, name: str, description: str) -> SubAgentTool:
        """
        Wraps this Agent as a Tool another Agent can call — the
        agent-calling-agent / delegation pattern. The returned tool takes
        a single `prompt` argument and runs this agent against it.

        Usage:
            specialist = Agent(provider=..., tools=[...], store=shared_store_url)
            planner = Agent(
                provider=...,
                tools=[specialist.as_tool("query_database", "Ask the database specialist a question")],
                store=shared_store_url,  # SAME store — required for the
                                          # sub-agent's run to be
                                          # independently resumable
            )

        If the sub-agent's run pauses for approval, the PARENT run also
        pauses (see SubAgentTool for why) — resuming requires resuming
        the sub-agent's run_id first, then resuming the parent. The
        parent's pending-approval record's missing_roles will contain
        "sub_agent:<run_id>" naming exactly which one.
        """
        return SubAgentTool(self, name=name, description=description)

    def as_handoff_target(self, name: str, description: str) -> HandoffTool:
        """
        Wraps this Agent as a HANDOFF target — distinct from as_tool().
        Calling the returned tool transfers the ENTIRE conversation to
        this agent, which takes over completely; the calling agent's run
        ends as soon as the handoff happens and never resumes control.

        Usage:
            billing_agent = Agent(provider=..., tools=[...], store=shared_store_url)
            router = Agent(
                provider=...,
                tools=[billing_agent.as_handoff_target("transfer_to_billing", "Hand off to the billing specialist")],
                store=shared_store_url,
            )
            result = await router.run("I have a question about my invoice")
            # result.status == COMPLETED, result.state.scratch["_handed_off_to"]
            # names the billing agent's NEW, separate run_id to follow.

        Use as_tool() instead if you want the original agent to stay in
        control and just ask the other agent a question (delegation,
        not a full handoff).
        """
        return HandoffTool(self, name=name, description=description)