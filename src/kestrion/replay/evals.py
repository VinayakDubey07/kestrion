"""
Replay-based evals: re-run a recorded run against a new model (shadow
eval, judged by an LLM) or against the recording itself (golden replay,
judged deterministically) — then diff the trajectories.

The orchestrations here are thin compositions of three honest primitives:

- ``RecordedLLMProvider`` — golden replay's zero-cost, no-model provider
- ``compare_runs`` — the deterministic structural diff
- ``LLMJudge`` — the optional LLM-as-judge layer on top of the diff

Two deliberate design choices:

1. **Original human decisions are replayed, not re-asked — at the same
   points.** A re-run that hits an approval or input gate pauses, the
   original's recorded decision (with its role, in order) is re-applied,
   and the run resumes — mirroring the original's exact pause/resume
   rhythm. The rhythm is load-bearing: the recorded LLM responses were
   produced *with* those pauses in the conversation, so pre-seeding
   approvals instead would change the message history and desync the
   recording. A gate the original never answered still pauses the
   re-run — that's a divergence, surfaced by the diff, never invented
   away.

2. **The judge never overrides the diff.** The structural diff is
   deterministic and reproducible; the judge only interprets the
   differences. A scorecard reports both, honestly separated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from kestrion.agent.agent import Agent
from kestrion.core.types import Checkpoint, CheckpointStore, Event, EventType
from kestrion.llm.base import LLMProvider, Message
from kestrion.replay.diff import ReplayDiff, compare_runs
from kestrion.replay.recorded import RecordedLLMProvider

VERDICTS = ("equivalent", "regression", "improved", "inconclusive")


# ---------------------------------------------------------------------------
# Extracting the original run's inputs from the durable record
# ---------------------------------------------------------------------------

def extract_initial_messages(checkpoint: Checkpoint | None) -> list[dict[str, Any]]:
    """
    The conversation prefix a replay should start from: the recorded
    run's ``_messages`` up to (not including) the first assistant turn —
    typically the system prompt plus the original user prompt.

    Honest limitation: if the recorded run compacted its history before
    finishing, the earliest messages may have been summarized away, in
    which case this prefix is the compacted form, not the verbatim
    original. Callers can override with an explicit prompt instead.
    """
    if checkpoint is None:
        return []
    messages = checkpoint.state.scratch.get("_messages") or []
    prefix: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "assistant":
            break
        prefix.append(message)
    return prefix


def seed_approvals_from_events(events: list[Event]) -> dict[str, list[str]]:
    """
    The set of (tool -> roles) the original run's humans approved — a
    summary view, in no particular order. See
    :func:`human_interventions_from_events` for the ordered form the
    orchestrations actually replay.
    """
    approvals: dict[str, list[str]] = {}
    for evt in events:
        payload = evt.payload or {}
        if evt.type == EventType.HUMAN_INTERVENTION and payload.get("reason") == "approval_granted":
            tool = payload.get("tool")
            role = payload.get("role", "__any__")
            if tool:
                approvals.setdefault(tool, [])
                if role not in approvals[tool]:
                    approvals[tool].append(role)
    return approvals


def human_interventions_from_events(
    events: list[Event],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    The original run's human interventions, in the order they happened:
    ``(approval_grants, inputs)`` where grants are ``(tool, role)``
    tuples and inputs are ``(tool, text)`` tuples.

    Order is load-bearing: the replay pauses at the same gates and
    re-applies the same decisions in the same sequence, so a multi-role
    chain ("engineer" then "manager") is replayed exactly, not just
    "all roles eventually granted".
    """
    grants: list[tuple[str, str]] = []
    inputs: list[tuple[str, str]] = []
    for evt in events:
        payload = evt.payload or {}
        if evt.type != EventType.HUMAN_INTERVENTION:
            continue
        tool = payload.get("tool")
        if payload.get("reason") == "approval_granted" and tool:
            grants.append((tool, payload.get("role", "__any__")))
        elif payload.get("reason") == "input_provided" and tool:
            inputs.append((tool, payload.get("text", "")))
    return grants, inputs


# ---------------------------------------------------------------------------
# The judge: interpretation, never ground truth
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = (
    "You are a meticulous, impartial evaluator of AI agent runs. "
    "You compare a recorded original run against a replay and judge whether "
    "the replay is equivalent, a regression, or an improvement. You must "
    "respond with a single JSON object and nothing else."
)


@dataclass(frozen=True)
class JudgeVerdict:
    verdict: str          # one of VERDICTS
    trajectory_fidelity: float | None   # 0.0 - 1.0, how faithfully the replay
                                        # followed the original tool trajectory
    output_quality: float | None        # 0.0 - 1.0, quality of the replay's
                                        # final output vs the original's
    rationale: str


def _extract_json_object(text: str | None) -> dict[str, Any] | None:
    """
    Best-effort JSON extraction from a model response: models wrap JSON
    in prose or fences despite instructions. Finds the first balanced
    ``{...}`` block.
    """
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        candidate = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(candidate, dict):
                        return candidate
                    break
        start = text.find("{", start + 1)
    return None


class LLMJudge:
    """
    LLM-as-judge over a :class:`ReplayDiff`. The judge sees the
    trajectories, statuses, and final outputs, and returns a strict-JSON
    verdict. Malformed judge output degrades to ``"inconclusive"`` with
    the raw text kept as the rationale — never a crash, never a made-up
    score.
    """

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider

    async def judge(self, diff: ReplayDiff) -> JudgeVerdict:
        payload = diff.to_dict()
        prompt = (
            "Compare this agent run replay against its recorded original.\n\n"
            f"Deterministic diff (JSON):\n{json.dumps(payload, indent=2, default=str)[:12000]}\n\n"
            "Respond with exactly one JSON object with keys: "
            '"verdict" ("equivalent" | "regression" | "improved" | "inconclusive"), '
            '"trajectory_fidelity" (0.0-1.0 or null), '
            '"output_quality" (0.0-1.0 or null), '
            'and "rationale" (a short explanation). '
            "If the deterministic diff already shows the trajectories are "
            "identical, verdict must be \"equivalent\"."
        )
        response = await self._provider.complete(
            messages=[Message(role="user", content=prompt)],
            tools=[],
            system=JUDGE_SYSTEM_PROMPT,
        )
        parsed = _extract_json_object(response.text)
        if parsed is None or parsed.get("verdict") not in VERDICTS:
            raw = (response.text or "")[:500]
            return JudgeVerdict(
                verdict="inconclusive",
                trajectory_fidelity=None,
                output_quality=None,
                rationale=f"Judge response was not parseable JSON: {raw!r}",
            )

        def _score(key: str) -> float | None:
            value = parsed.get(key)
            if isinstance(value, (int, float)):
                return max(0.0, min(1.0, float(value)))
            return None

        return JudgeVerdict(
            verdict=parsed["verdict"],
            trajectory_fidelity=_score("trajectory_fidelity"),
            output_quality=_score("output_quality"),
            rationale=str(parsed.get("rationale", ""))[:2000],
        )


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------

@dataclass
class EvalScorecard:
    """A replay eval's full result: the deterministic diff plus the
    optional judged interpretation, kept explicitly separate."""

    diff: ReplayDiff
    verdict: JudgeVerdict | None = None   # None = no judge configured
    judged: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = self.diff.to_dict()
        data["judged"] = self.judged
        data["verdict"] = self.verdict.verdict if self.verdict else None
        return data

    def render_markdown(self) -> str:
        parts = [
            "# Kestrion Replay Eval",
            "",
            f"- **Original run:** `{self.diff.original_run_id}`",
            f"- **Replayed run:** `{self.diff.replayed_run_id}`",
            f"- **Identical (deterministic):** {'YES' if self.diff.identical else 'NO'}",
        ]
        if self.verdict is not None:
            parts.extend(
                [
                    f"- **Judge verdict:** `{self.verdict.verdict}`"
                    + (
                        f" (trajectory fidelity {self.verdict.trajectory_fidelity:.2f},"
                        f" output quality {self.verdict.output_quality:.2f})"
                        if self.verdict.trajectory_fidelity is not None
                        and self.verdict.output_quality is not None
                        else ""
                    ),
                    "",
                    f"**Judge rationale:** {self.verdict.rationale}",
                ]
            )
        parts.extend(["", "## Deterministic diff", "", self.diff.render_markdown()])
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Orchestrations
# ---------------------------------------------------------------------------

async def _drive_with_mirrors(
    agent: Agent,
    result: Any,
    grants: list[tuple[str, str]],
    inputs: list[tuple[str, str]],
) -> Any:
    from kestrion.core.types import RunStatus

    grant_index = 0
    input_index = 0
    while result.status == RunStatus.WAITING_ON_HUMAN:
        scratch = result.state.scratch
        pending_approval = scratch.get("_pending_approval") or {}
        pending_input = scratch.get("_pending_input") or {}

        if pending_approval.get("tool"):
            tool = pending_approval["tool"]
            if grant_index < len(grants) and grants[grant_index][0] == tool:
                role = grants[grant_index][1]
                grant_index += 1
                result = await agent.approve(result.run_id, tool=tool, role=role)
                continue
            break  # gate the original never granted (or a different tool)

        if pending_input.get("tool"):
            tool = pending_input["tool"]
            if input_index < len(inputs) and inputs[input_index][0] == tool:
                tool, text = inputs[input_index]
                input_index += 1
                result = await agent.provide_input(result.run_id, text=text, tool=tool)
                continue
            break

        break  # waiting with no pending record — surface as-is

    return result


async def golden_replay(
    agent: Agent,
    store: CheckpointStore,
    original_run_id: str,
    *,
    prompt_messages: list[dict[str, Any]] | None = None,
    replay_approvals: bool = True,
) -> ReplayDiff:
    """
    Re-execute a recorded run with ZERO live model calls.

    Binds a :class:`RecordedLLMProvider` seeded from the original run's
    event log to ``agent`` and replays the original's initial messages
    (or ``prompt_messages`` if given). If the original paused for human
    approvals or input, the re-run pauses at the same points and the
    original's recorded decisions are re-applied in order — the pause/
    resume rhythm matters, because the recorded responses were produced
    in exactly that rhythm. The re-run is itself a normal durable run in
    ``store`` — inspectable with ``kestrion trace``.

    Returns the deterministic diff; ``diff.identical`` is the pass
    condition. Any divergence means code, tools, or prompts drifted
    since the recording — exactly what CI should fail on.
    """
    events = await store.events_since(original_run_id, 0)
    if not events:
        from kestrion.core.errors import CheckpointNotFoundError

        raise CheckpointNotFoundError(original_run_id)
    checkpoint = await store.latest(original_run_id)

    messages = prompt_messages or extract_initial_messages(checkpoint)
    if not messages:
        raise ValueError(
            f"Run {original_run_id!r} has no extractable initial messages "
            "(no _messages in its final state — possibly compacted away). "
            "Pass prompt_messages= explicitly."
        )

    agent.rebind(provider=RecordedLLMProvider.from_events(events), store=store)
    result = await agent.run_with_history(messages)
    if replay_approvals:
        grants, inputs = human_interventions_from_events(events)
        result = await _drive_with_mirrors(agent, result, grants, inputs)
    return await compare_runs(store, original_run_id, result.run_id)


async def run_eval(
    agent: Agent,
    store: CheckpointStore,
    original_run_id: str,
    provider: LLMProvider,
    *,
    judge_provider: LLMProvider | None = None,
    prompt_messages: list[dict[str, Any]] | None = None,
    replay_approvals: bool = True,
) -> EvalScorecard:
    """
    Shadow-eval a recorded run against a new model: re-run the original
    prompt through ``provider`` (a live model), pausing and re-applying
    the original's human decisions wherever the new run hits the same
    gates. The trajectory is diffed deterministically, then
    ``judge_provider`` (if given) interprets the diff. The re-run is a
    normal durable run in ``store``.

    Returns the :class:`EvalScorecard` — diff and verdict separated, so
    callers can gate CI on either.
    """
    events = await store.events_since(original_run_id, 0)
    if not events:
        from kestrion.core.errors import CheckpointNotFoundError

        raise CheckpointNotFoundError(original_run_id)
    checkpoint = await store.latest(original_run_id)

    messages = prompt_messages or extract_initial_messages(checkpoint)
    if not messages:
        raise ValueError(
            f"Run {original_run_id!r} has no extractable initial messages. "
            "Pass prompt_messages= explicitly."
        )

    agent.rebind(provider=provider, store=store)
    result = await agent.run_with_history(messages)
    if replay_approvals:
        grants, inputs = human_interventions_from_events(events)
        result = await _drive_with_mirrors(agent, result, grants, inputs)

    diff = await compare_runs(store, original_run_id, result.run_id)

    verdict = None
    judged = False
    if judge_provider is not None:
        verdict = await LLMJudge(judge_provider).judge(diff)
        judged = True
    return EvalScorecard(diff=diff, verdict=verdict, judged=judged)


# ---------------------------------------------------------------------------
# Provider construction from CLI-style specs ("ollama:qwen3.5:9b")
# ---------------------------------------------------------------------------

def build_provider(spec: str) -> LLMProvider:
    """
    Parse ``<provider>:<model>`` into a provider instance. Import errors
    surface with the pip-extra hint, since providers live behind
    optional extras by design.
    """
    provider_name, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(
            f"Invalid model spec {spec!r}. Expected '<provider>:<model>', "
            "e.g. 'ollama:qwen3.5:9b', 'openai:gpt-4o-mini', "
            "'anthropic:claude-sonnet-4-6'."
        )
    if provider_name == "ollama":
        from kestrion.llm.ollama_provider import OllamaProvider

        return OllamaProvider(model=model)
    if provider_name == "openai":
        from kestrion.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(model=model)
    if provider_name == "anthropic":
        from kestrion.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(model=model)
    raise ValueError(
        f"Unknown provider {provider_name!r} in spec {spec!r}. "
        "Supported: ollama, openai, anthropic."
    )
