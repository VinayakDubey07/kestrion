"""
Structural comparison of two runs' event logs — the honest, deterministic
half of replay evals, usable with no LLM at all.

Everything compared here is read from the durable record (events +
latest checkpoint), never from in-memory state, so a diff is reproducible
by anyone with the same store.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from kestrion.core.types import Checkpoint, CheckpointStore, Event, EventType


@dataclass(frozen=True)
class ToolCallRecord:
    """One tool invocation as it appears in the log: name, args, and the
    stringified output the run recorded (``TOOL_CALL_COMPLETED`` truncates
    outputs to 2000 chars — the diff compares exactly what the log holds)."""

    tool: str
    args: dict[str, Any]
    output: str | None = None


def tool_calls_from_events(events: list[Event]) -> list[ToolCallRecord]:
    """
    The ordered trajectory of tool invocations: every TOOL_CALL_STARTED,
    joined with its TOOL_CALL_COMPLETED output. The agent loop runs a
    turn's calls concurrently, so per-call ids — when present — are the
    reliable join key; without them, outputs attach to the first
    outputless record for the same tool name.
    """
    rows: list[dict[str, Any]] = []
    by_call_id: dict[str, dict[str, Any]] = {}
    row: dict[str, Any] | None
    for evt in events:
        payload = evt.payload or {}
        if evt.type == EventType.TOOL_CALL_STARTED:
            row = {"tool": payload.get("tool", "?"), "args": payload.get("args") or {}, "output": None}
            rows.append(row)
            call_id = payload.get("tool_call_id")
            if call_id:
                by_call_id[call_id] = row
        elif evt.type == EventType.TOOL_CALL_COMPLETED:
            call_id = payload.get("tool_call_id")
            row = by_call_id.pop(call_id) if call_id and call_id in by_call_id else None
            if row is None:
                for candidate in rows:
                    if candidate["tool"] == payload.get("tool") and candidate["output"] is None:
                        row = candidate
                        break
            if row is not None:
                row["output"] = str(payload.get("output"))
    return [ToolCallRecord(tool=r["tool"], args=r["args"], output=r["output"]) for r in rows]


def llm_call_count(events: list[Event]) -> int:
    return sum(1 for evt in events if evt.type == EventType.LLM_CALL_COMPLETED)


@dataclass
class ReplayDiff:
    """Deterministic structural comparison of a recorded run vs a replay."""

    original_run_id: str
    replayed_run_id: str
    original_status: str
    replayed_status: str
    original_tool_calls: list[ToolCallRecord]
    replayed_tool_calls: list[ToolCallRecord]
    original_final_output: str
    replayed_final_output: str
    original_tokens: int
    replayed_tokens: int
    original_cost_usd: float
    replayed_cost_usd: float
    original_llm_calls: int
    replayed_llm_calls: int

    @property
    def status_match(self) -> bool:
        return self.original_status == self.replayed_status

    @property
    def tool_calls_match(self) -> bool:
        """Names + args of the trajectory, in order."""
        return [(c.tool, c.args) for c in self.original_tool_calls] == [
            (c.tool, c.args) for c in self.replayed_tool_calls
        ]

    @property
    def tool_results_match(self) -> bool:
        """Names + args + outputs. Catches tool-behavior drift even when
        the recorded LLM responses mask it."""
        return self.original_tool_calls == self.replayed_tool_calls

    @property
    def first_divergent_tool_call(self) -> int | None:
        """0-based index of the first trajectory divergence, None if none."""
        for i, (orig, replay) in enumerate(zip(self.original_tool_calls, self.replayed_tool_calls)):
            if (orig.tool, orig.args) != (replay.tool, replay.args):
                return i
        if len(self.original_tool_calls) != len(self.replayed_tool_calls):
            return min(len(self.original_tool_calls), len(self.replayed_tool_calls))
        return None

    @property
    def final_output_match(self) -> bool:
        return self.original_final_output == self.replayed_final_output

    @property
    def identical(self) -> bool:
        return (
            self.status_match
            and self.tool_results_match
            and self.final_output_match
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_run_id": self.original_run_id,
            "replayed_run_id": self.replayed_run_id,
            "status_match": self.status_match,
            "original_status": self.original_status,
            "replayed_status": self.replayed_status,
            "tool_calls_match": self.tool_calls_match,
            "tool_results_match": self.tool_results_match,
            "first_divergent_tool_call": self.first_divergent_tool_call,
            "final_output_match": self.final_output_match,
            "identical": self.identical,
            "original_tool_calls": [
                {"tool": c.tool, "args": c.args, "output": c.output} for c in self.original_tool_calls
            ],
            "replayed_tool_calls": [
                {"tool": c.tool, "args": c.args, "output": c.output} for c in self.replayed_tool_calls
            ],
            "original_final_output": self.original_final_output,
            "replayed_final_output": self.replayed_final_output,
            "original_tokens": self.original_tokens,
            "replayed_tokens": self.replayed_tokens,
            "original_cost_usd": self.original_cost_usd,
            "replayed_cost_usd": self.replayed_cost_usd,
            "original_llm_calls": self.original_llm_calls,
            "replayed_llm_calls": self.replayed_llm_calls,
        }

    def render(self) -> str:
        """Terminal-oriented summary; ``render_markdown`` is the report form."""
        lines = [
            f"status      {'MATCH' if self.status_match else 'DIVERGED'}"
            f"  (original: {self.original_status}, replay: {self.replayed_status})",
            f"tool calls  {'MATCH' if self.tool_results_match else 'DIVERGED'}"
            f"  ({len(self.original_tool_calls)} original -> {len(self.replayed_tool_calls)} replayed)",
        ]
        if self.first_divergent_tool_call is not None:
            lines.append(f"first divergence at tool call #{self.first_divergent_tool_call + 1}")
        lines.append(
            f"final output {'MATCH' if self.final_output_match else 'DIVERGED'}"
            f"  (tokens {self.original_tokens} -> {self.replayed_tokens},"
            f" cost ${self.original_cost_usd:.5f} -> ${self.replayed_cost_usd:.5f})"
        )
        if self.original_final_output != self.replayed_final_output:
            lines.append(f"  original: {self.original_final_output[:200]!r}")
            lines.append(f"  replay:   {self.replayed_final_output[:200]!r}")
        return "\n".join(lines)

    def render_markdown(self) -> str:
        def _fmt_calls(calls: list[ToolCallRecord]) -> str:
            if not calls:
                return "_(none)_"
            rows = []
            for i, c in enumerate(calls):
                output = "" if c.output is None else f" -> `{c.output[:120]}`"
                rows.append(f"| {i + 1} | `{c.tool}` | `{json.dumps(c.args)[:200]}` |{output} |")
            return "\n".join(rows)

        return "\n".join(
            [
                "| Property | Original | Replayed | Match |",
                "|---|---|---|---|",
                f"| Run ID | `{self.original_run_id}` | `{self.replayed_run_id}` | |",
                f"| Status | `{self.original_status}` | `{self.replayed_status}` |"
                f" {'✅' if self.status_match else '❌'} |",
                f"| Tool calls | {len(self.original_tool_calls)} | {len(self.replayed_tool_calls)} |"
                f" {'✅' if self.tool_results_match else '❌'} |",
                f"| LLM calls | {self.original_llm_calls} | {self.replayed_llm_calls} | |",
                f"| Tokens | {self.original_tokens} | {self.replayed_tokens} | |",
                f"| Cost (USD) | ${self.original_cost_usd:.5f} | ${self.replayed_cost_usd:.5f} | |",
                f"| Final output | `{str(self.original_final_output)[:200]}` |"
                f" `{str(self.replayed_final_output)[:200]}` |"
                f" {'✅' if self.final_output_match else '❌'} |",
                "",
                "#### Original tool calls",
                "| # | Tool | Args | Output |",
                "|---|---|---|---|",
                _fmt_calls(self.original_tool_calls),
                "",
                "#### Replayed tool calls",
                "| # | Tool | Args | Output |",
                "|---|---|---|---|",
                _fmt_calls(self.replayed_tool_calls),
            ]
        )


def _final_output(checkpoint: Checkpoint | None) -> str:
    if checkpoint is None:
        return ""
    output = checkpoint.state.scratch.get("final_output")
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    try:
        return json.dumps(output, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(output)


async def _snapshot(store: CheckpointStore, run_id: str) -> tuple[list[Event], Checkpoint | None, str]:
    events = await store.events_since(run_id, 0)
    checkpoint = await store.latest(run_id)
    status = checkpoint.state.status.value if checkpoint else "unknown"
    return events, checkpoint, status


async def compare_runs(store: CheckpointStore, original_run_id: str, replayed_run_id: str) -> ReplayDiff:
    """
    Compare two runs purely from the durable record. The replayed run's
    tool-call outputs are compared too, so a tool that quietly changed
    behavior is caught even when the LLM responses are replayed verbatim.
    """
    original_events, original_ckpt, original_status = await _snapshot(store, original_run_id)
    replayed_events, replayed_ckpt, replayed_status = await _snapshot(store, replayed_run_id)

    def _tokens(ckpt: Checkpoint | None) -> int:
        return ckpt.state.total_tokens if ckpt else 0

    def _cost(ckpt: Checkpoint | None) -> float:
        return ckpt.state.total_cost_usd if ckpt else 0.0

    return ReplayDiff(
        original_run_id=original_run_id,
        replayed_run_id=replayed_run_id,
        original_status=original_status,
        replayed_status=replayed_status,
        original_tool_calls=tool_calls_from_events(original_events),
        replayed_tool_calls=tool_calls_from_events(replayed_events),
        original_final_output=_final_output(original_ckpt),
        replayed_final_output=_final_output(replayed_ckpt),
        original_tokens=_tokens(original_ckpt),
        replayed_tokens=_tokens(replayed_ckpt),
        original_cost_usd=_cost(original_ckpt),
        replayed_cost_usd=_cost(replayed_ckpt),
        original_llm_calls=llm_call_count(original_events),
        replayed_llm_calls=llm_call_count(replayed_events),
    )
