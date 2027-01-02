"""
Golden replay's provider: serves LLM responses recorded in a run's event
log, in order — so an agent run can be re-executed with zero live model
calls, zero cost, and zero flakiness.

Why this is possible at all: the agent loop records every LLM turn as an
``LLM_CALL_COMPLETED`` event with full fidelity — text, tool calls, stop
reason, tokens, cost — before the run continues (see ``_AgentLoopNode``).
The event log is therefore a complete transcript of the model's side of
the conversation, which is exactly what this provider replays.

Semantics, stated honestly:

- **Sequential serving.** Responses are served in the order they were
  recorded. A replay that follows the same trajectory asks for them in
  the same order and reproduces the run exactly. If the code or tools
  have drifted, the trajectory diverges and the divergence surfaces in
  ``kestrion.replay.compare_runs`` — that is the point.
- **Requests are not verified.** V1 serves the next recorded response
  regardless of the request's message history. A strict request-hash
  check is deliberate future work, not a silent claim.
- **Compaction caveat.** If the recorded agent ran with history
  compaction enabled, the SummarizationNode's LLM calls are part of the
  recorded sequence too; golden-replay agents that compact at different
  points will desync. Disable compaction thresholds for golden replay.
- **Sub-agents are not covered.** Sub-agent runs live in their own event
  logs; replaying a parent does not replay a sub-agent's provider. Give
  each sub-agent its own RecordedLLMProvider seeded from its own run.
"""

from __future__ import annotations

from typing import Any

from kestrion.core.types import CheckpointStore, Event, EventType, ToolSpec
from kestrion.llm.base import LLMResponse, Message, ToolCallRequest


class ReplayExhaustedError(RuntimeError):
    """
    The replay made more LLM calls than the recorded run contains. This
    means the replayed trajectory diverged (extra LLM turns), and there
    is no honest recorded response left to serve.
    """

    def __init__(self, served: int, recorded: int) -> None:
        super().__init__(
            f"Replay exhausted the recorded LLM responses: served {served} of "
            f"{recorded} and was asked for another. The replayed run diverged "
            "from the recorded trajectory (more LLM turns than the original)."
        )
        self.served = served
        self.recorded = recorded


def _response_from_event(evt: Event) -> LLMResponse:
    payload = evt.payload or {}
    tool_calls = [
        ToolCallRequest(
            id=tc.get("id", f"replay_call_{i}"),
            name=tc["name"],
            arguments=dict(tc.get("arguments") or {}),
        )
        for i, tc in enumerate(payload.get("tool_calls") or [])
    ]
    return LLMResponse(
        text=payload.get("text"),
        tool_calls=tool_calls,
        tokens_in=evt.tokens_in,
        tokens_out=evt.tokens_out,
        cost_usd=evt.cost_usd,
        stop_reason=payload.get("stop_reason"),
    )


class RecordedLLMProvider:
    """
    An ``LLMProvider`` that replays recorded responses instead of calling
    a model. Satisfies the provider Protocol structurally, so it can be
    bound to any agent via ``Agent.rebind(provider=...)``.

    Token/cost fields on served responses are the *recorded* values, so a
    golden replay reports the original run's accounting, not zeros —
    useful for cost-regression diffs.
    """

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self._index = 0

    @classmethod
    def from_events(cls, events: list[Event]) -> "RecordedLLMProvider":
        """Seed from a run's event list (``store.events_since(run_id, 0)``)."""
        responses = [
            _response_from_event(evt)
            for evt in events
            if evt.type == EventType.LLM_CALL_COMPLETED
        ]
        return cls(responses)

    @classmethod
    async def from_run(cls, store: CheckpointStore, run_id: str) -> "RecordedLLMProvider":
        """Seed from a recorded run in a store."""
        events = await store.events_since(run_id, 0)
        return cls.from_events(events)

    @property
    def calls_served(self) -> int:
        return self._index

    @property
    def calls_recorded(self) -> int:
        return len(self._responses)

    @property
    def exhausted(self) -> bool:
        return self._index >= len(self._responses)

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system: str | None = None,
        output_schema: Any = None,
        **_: Any,
    ) -> LLMResponse:
        if self._index >= len(self._responses):
            raise ReplayExhaustedError(self._index, len(self._responses))
        response = self._responses[self._index]
        self._index += 1
        return response
