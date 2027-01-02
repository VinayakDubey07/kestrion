"""
Event subscriptions (#8): registry semantics, engine delivery guarantees,
handler error isolation, fork replay suppression, webhook forwarding, and
the Agent.on() sugar.

The delivery-guarantee tests are the heart of this file: an async handler
(e.g. a webhook POST) must have COMPLETED by the time the engine call that
produced its event returns. That postcondition is what separates this from
the fire-and-forget pattern filed as #26.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kestrion.agent.agent import Agent
from kestrion.agent.decorators import tool
from kestrion.core.engine import Engine
from kestrion.core.subscriptions import SubscriberRegistry, is_async_handler
from kestrion.core.types import (
    AgentState,
    Event,
    EventType,
    NodeResult,
    RunStatus,
    Tool,
    ToolResult,
    ToolSpec,
)
from kestrion.webhooks import WebhookForwarder


# ---------------------------------------------------------------------------
# Minimal engine doubles (same shape as test_engine.py's, in-file per the
# test-suite convention: a failure here should point at subscriptions, not
# at example-specific logic).
# ---------------------------------------------------------------------------

class EchoTool(Tool):
    spec = ToolSpec(
        name="echo",
        description="Returns whatever it's given",
        parameters={"type": "object", "properties": {"value": {"type": "string"}}},
        requires_approval=False,
    )

    async def call(self, **kwargs) -> ToolResult:
        return ToolResult(tool_name=self.spec.name, output=kwargs.get("value"))


class MutatingTool(Tool):
    spec = ToolSpec(
        name="mutate",
        description="Simulates an external side effect",
        parameters={"type": "object", "properties": {}},
        requires_approval=True,
    )

    async def call(self, **kwargs) -> ToolResult:
        return ToolResult(tool_name=self.spec.name, output={"mutated": True})


class StepOneNode:
    """Calls the safe tool, then advances to step_two."""

    name = "step_one"

    def __init__(self, engine_ref: dict):
        self._engine_ref = engine_ref

    async def run(self, state: AgentState) -> NodeResult:
        engine = self._engine_ref["engine"]
        result = await engine.call_tool(state, "echo", value="hello")
        return NodeResult(next_node="step_two", state_updates={"echoed": result.output})


class TerminalStepOneNode(StepOneNode):
    """Calls the safe tool and completes — used for full-lifecycle tests."""

    async def run(self, state: AgentState) -> NodeResult:
        engine = self._engine_ref["engine"]
        result = await engine.call_tool(state, "echo", value="hello")
        return NodeResult(next_node=None, state_updates={"echoed": result.output})


class StepTwoNode:
    """Calls the gated tool, which pauses the run for approval."""

    name = "step_two"

    def __init__(self, engine_ref: dict):
        self._engine_ref = engine_ref

    async def run(self, state: AgentState) -> NodeResult:
        engine = self._engine_ref["engine"]
        result = await engine.call_tool(state, "mutate")
        return NodeResult(next_node=None, state_updates={"mutate_result": result.output})


def build_engine(store, terminal: bool = False) -> Engine:
    """Two-node graph: echo then a gated mutate (run pauses at approval),
    or a single terminal echo node for full-lifecycle tests."""
    engine_ref: dict = {}
    nodes: dict = (
        {"step_one": TerminalStepOneNode(engine_ref)}
        if terminal
        else {"step_one": StepOneNode(engine_ref), "step_two": StepTwoNode(engine_ref)}
    )
    engine = Engine(
        nodes=nodes,  # type: ignore[arg-type]
        tools={"echo": EchoTool(), "mutate": MutatingTool()},
        store=store,
        entry_node="step_one",
    )
    engine_ref["engine"] = engine
    return engine


def _evt(type_: EventType, **payload) -> Event:
    return Event.create(run_id="run_test", type=type_, payload=payload)


# ---------------------------------------------------------------------------
# SubscriberRegistry unit tests
# ---------------------------------------------------------------------------

def test_registry_exact_matches_then_wildcard_in_subscription_order():
    registry = SubscriberRegistry()
    seen: list[str] = []

    registry.subscribe(EventType.TOOL_CALL_STARTED, lambda e: seen.append("first"))
    registry.subscribe("*", lambda e: seen.append("wildcard"))
    registry.subscribe(EventType.TOOL_CALL_STARTED, lambda e: seen.append("second"))

    for handler in registry.handlers_for(_evt(EventType.TOOL_CALL_STARTED)):
        handler(_evt(EventType.TOOL_CALL_STARTED))

    assert seen == ["first", "second", "wildcard"]


def test_registry_accepts_event_type_string_value():
    registry = SubscriberRegistry()
    hits: list[EventType] = []
    registry.subscribe("tool_call_started", lambda e: hits.append(e.type))

    for handler in registry.handlers_for(_evt(EventType.TOOL_CALL_STARTED)):
        handler(_evt(EventType.TOOL_CALL_STARTED))

    assert hits == [EventType.TOOL_CALL_STARTED]


def test_unsubscribe_stops_delivery_and_is_idempotent():
    registry = SubscriberRegistry()
    hits: list[str] = []
    stop = registry.subscribe("*", lambda e: hits.append(e.type.value))
    assert len(registry) == 1

    stop()
    stop()  # idempotent by contract

    assert len(registry) == 0
    for handler in registry.handlers_for(_evt(EventType.RUN_STARTED)):
        handler(_evt(EventType.RUN_STARTED))
    assert hits == []


def test_is_async_handler_detects_sync_async_and_callable_objects():
    async def async_fn(evt: Event) -> None: ...

    class CallableObject:
        async def __call__(self, evt: Event) -> None: ...

    assert not is_async_handler(lambda e: None)
    assert is_async_handler(async_fn)
    assert is_async_handler(CallableObject())
    assert is_async_handler(WebhookForwarder("http://127.0.0.1:1/hook"))


# ---------------------------------------------------------------------------
# Engine integration: matching + ordering
# ---------------------------------------------------------------------------

async def test_wildcard_subscriber_sees_run_lifecycle_in_order(tmp_store):
    engine = build_engine(tmp_store)
    seen: list[str] = []
    engine.subscribe("*", lambda e: seen.append(e.type.value))

    state = await engine.start()

    assert state.status == RunStatus.WAITING_ON_HUMAN
    assert seen[0] == "run_started"
    assert "tool_call_started" in seen
    assert "tool_call_completed" in seen
    assert "human_intervention" in seen
    assert "checkpoint_saved" in seen


async def test_type_subscriber_only_receives_matching_events(tmp_store):
    engine = build_engine(tmp_store, terminal=True)
    seen: list[str] = []
    engine.subscribe(EventType.TOOL_CALL_COMPLETED, lambda e: seen.append(e.payload["tool"]))

    await engine.start()

    assert seen == ["echo"]


async def test_engine_subscribe_unsubscribe_stops_delivery(tmp_store):
    engine = build_engine(tmp_store, terminal=True)
    hits: list[str] = []
    stop = engine.subscribe(EventType.TOOL_CALL_STARTED, lambda e: hits.append(e.type.value))
    stop()

    await engine.start()

    assert hits == []


async def test_record_event_notifies_subscribers(tmp_store):
    engine = build_engine(tmp_store, terminal=True)
    seen: list[str] = []
    engine.subscribe(EventType.LLM_CALL_COMPLETED, lambda e: seen.append(e.event_id))

    state = AgentState(run_id="run_manual")
    evt = Event.create(
        run_id="run_manual",
        type=EventType.LLM_CALL_COMPLETED,
        payload={"model": "fake"},
        tokens_in=10,
        tokens_out=5,
    )
    await engine.record_event(state, evt)

    assert seen == [evt.event_id]


# ---------------------------------------------------------------------------
# Engine integration: delivery guarantees (drain semantics)
# ---------------------------------------------------------------------------

async def test_async_handler_completes_before_start_returns(tmp_store):
    """The anti-#26 test: a slow async handler is drained before the call
    that produced its event returns — delivery is a postcondition, not a
    fire-and-forget hope."""
    engine = build_engine(tmp_store, terminal=True)
    delivered: list[str] = []

    async def slow_handler(evt: Event) -> None:
        await asyncio.sleep(0.05)
        delivered.append(evt.type.value)

    engine.subscribe(EventType.RUN_COMPLETED, slow_handler)

    state = await engine.start()

    assert state.status == RunStatus.COMPLETED
    assert delivered == ["run_completed"]


async def test_async_handler_completes_before_approval_pause_returns(tmp_store):
    engine = build_engine(tmp_store)
    notified: list[str] = []

    async def slow_slack(evt: Event) -> None:
        await asyncio.sleep(0.05)
        notified.append(evt.payload.get("reason"))

    engine.subscribe(EventType.HUMAN_INTERVENTION, slow_slack)

    state = await engine.start()

    assert state.status == RunStatus.WAITING_ON_HUMAN
    assert notified == ["approval_required"]


async def test_approval_flow_notifies_on_pause_grant_and_flushes_before_return(tmp_store):
    """Issue #8's motivating example end to end: pause -> Slack-style
    notification, approve -> audit-style async notification, with the
    approve() call guaranteeing the audit handler finished."""
    engine = build_engine(tmp_store)
    notices: list[tuple[str, str]] = []

    def notify_slack(evt: Event) -> None:
        reason = evt.payload.get("reason")
        if reason in ("approval_required", "approval_granted"):
            notices.append((reason, evt.payload["tool"]))

    engine.subscribe(EventType.HUMAN_INTERVENTION, notify_slack)

    state = await engine.start()
    assert notices == [("approval_required", "mutate")]

    async def slow_audit(evt: Event) -> None:
        await asyncio.sleep(0.05)
        notices.append(("audit_flushed", evt.payload["tool"]))

    engine.subscribe(EventType.HUMAN_INTERVENTION, slow_audit)
    await engine.approve_pending_tool(state.run_id)

    assert notices[-1] == ("audit_flushed", "mutate")
    assert ("approval_granted", "mutate") in notices


# ---------------------------------------------------------------------------
# Engine integration: error isolation — a broken handler must never
# corrupt a durable run
# ---------------------------------------------------------------------------

async def test_sync_handler_exception_is_isolated(tmp_store):
    engine = build_engine(tmp_store)
    survived: list[str] = []

    def broken_webhook(evt: Event) -> None:
        raise RuntimeError("webhook endpoint misconfigured")

    engine.subscribe("*", broken_webhook)
    engine.subscribe("*", lambda e: survived.append(e.type.value))

    state = await engine.start()

    assert state.status == RunStatus.WAITING_ON_HUMAN
    assert "run_started" in survived  # other handlers unaffected


async def test_async_handler_exception_is_isolated_at_drain(tmp_store):
    engine = build_engine(tmp_store, terminal=True)

    async def failing_delivery(evt: Event) -> None:
        raise ValueError("webhook host unreachable")

    engine.subscribe(EventType.RUN_COMPLETED, failing_delivery)

    state = await engine.start()  # must not raise

    assert state.status == RunStatus.COMPLETED


# ---------------------------------------------------------------------------
# Fork: replayed history is silent by design
# ---------------------------------------------------------------------------

async def test_fork_replays_cloned_history_without_renotifying(tmp_store):
    engine = build_engine(tmp_store)
    hits: list[tuple[str, str]] = []
    engine.subscribe("*", lambda e: hits.append((e.run_id, e.type.value)))

    state = await engine.start()
    before = list(hits)

    fork_id = await engine.fork(state.run_id, at_seq=state.last_event_seq)

    # The replay itself is silent. The one genuinely NEW event the fork
    # produces is its own CHECKPOINT_SAVED on the new run.
    assert hits == before + [(fork_id, "checkpoint_saved")]


# ---------------------------------------------------------------------------
# WebhookForwarder against a real local HTTP server
# ---------------------------------------------------------------------------

class _CaptureHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 — http.server API naming
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        self.server.requests.append(json.loads(body))  # type: ignore[attr-defined]
        self.send_response(self.server.status_code)  # type: ignore[attr-defined]
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args) -> None:
        pass  # keep test output quiet


@pytest.fixture
def capture_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CaptureHandler)
    server.requests = []  # type: ignore[attr-defined]
    server.status_code = 200  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    thread.join(timeout=5)
    server.server_close()


async def test_webhook_forwarder_posts_events_from_a_real_run(tmp_store, capture_server):
    url = f"http://127.0.0.1:{capture_server.server_port}/hook"
    engine = build_engine(tmp_store)
    engine.subscribe("*", WebhookForwarder(url))

    state = await engine.start()

    posted_types = [r["type"] for r in capture_server.requests]
    assert "run_started" in posted_types
    assert "tool_call_completed" in posted_types
    assert "human_intervention" in posted_types

    posted_run_ids = {r["run_id"] for r in capture_server.requests}
    assert posted_run_ids == {state.run_id}

    sample = next(r for r in capture_server.requests if r["type"] == "tool_call_completed")
    assert sample["payload"]["tool"] == "echo"
    assert sample["event_id"].startswith("evt_")
    assert "timestamp" in sample  # datetime serialized, not crashed


async def test_failing_webhook_endpoint_never_breaks_the_run(tmp_store, capture_server):
    capture_server.status_code = 500
    url = f"http://127.0.0.1:{capture_server.server_port}/hook"
    engine = build_engine(tmp_store, terminal=True)
    engine.subscribe("*", WebhookForwarder(url))

    state = await engine.start()

    assert state.status == RunStatus.COMPLETED  # run healthy despite 500s
    assert capture_server.requests  # delivery was attempted, then isolated


# ---------------------------------------------------------------------------
# Agent.on() sugar
# ---------------------------------------------------------------------------

class FakeProviderCallsToolThenFinishes:
    """First turn: call the tool. Second turn: produce a final answer."""

    def __init__(self):
        self.call_count = 0

    async def complete(self, messages, tools, system=None):
        self.call_count += 1
        if self.call_count == 1:
            from kestrion.llm.base import LLMResponse, ToolCallRequest

            return LLMResponse(
                text=None,
                tool_calls=[
                    ToolCallRequest(id="call_1", name="get_cluster_state", arguments={})
                ],
                tokens_in=50, tokens_out=20, cost_usd=0.001,
                stop_reason="tool_use",
            )
        from kestrion.llm.base import LLMResponse

        return LLMResponse(
            text="checkout-api has 2 replicas.",
            tool_calls=[],
            tokens_in=80, tokens_out=15, cost_usd=0.002,
            stop_reason="end_turn",
        )


@tool
def get_cluster_state() -> dict:
    """Read current deployment replica counts."""
    return {"deployment": "checkout-api", "replicas": 2}


def _store_url(tmp_store) -> str:
    return f"sqlite:///{tmp_store.path}"


async def test_agent_on_fires_for_matching_events_and_unsubscribes(tmp_store):
    agent = Agent(
        provider=FakeProviderCallsToolThenFinishes(),
        tools=[get_cluster_state],
        store=_store_url(tmp_store),
    )
    seen: list[str] = []

    stop = agent.on(EventType.TOOL_CALL_STARTED, lambda e: seen.append(e.type.value))
    result = await agent.run("How many replicas does checkout-api have?")

    assert result.status.value == "completed"
    assert seen == ["tool_call_started"]

    stop()
    result = await agent.run("Check again")
    assert seen == ["tool_call_started"]  # no further delivery after unsubscribe


async def test_agent_on_async_handler_drained_before_run_returns(tmp_store):
    agent = Agent(
        provider=FakeProviderCallsToolThenFinishes(),
        tools=[get_cluster_state],
        store=_store_url(tmp_store),
    )
    delivered: list[str] = []

    async def slow_webhook(evt: Event) -> None:
        await asyncio.sleep(0.05)
        delivered.append(evt.type.value)

    agent.on(EventType.RUN_COMPLETED, slow_webhook)
    result = await agent.run("How many replicas does checkout-api have?")

    assert result.status.value == "completed"
    assert delivered == ["run_completed"]
