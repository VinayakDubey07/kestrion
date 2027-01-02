"""
Replay-based evals for Kestrion — re-run recorded runs deterministically
(golden replay) or against a new model (shadow eval), then diff.

The event log every run already produces is a complete, durable transcript.
This package turns it from an internal mechanism into a testing
superpower:

- **Golden replay** (`kestrion replay`): re-execute a recorded run with
  every LLM call served from the log — zero live models, zero cost, zero
  flakiness — and fail on any drift in trajectory or output. CI-able.
- **Shadow eval** (`kestrion eval`): re-run the original prompt through a
  new model, diff the trajectories deterministically, and optionally
  have an LLM judge interpret the difference with a scorecard.
"""

from kestrion.replay.diff import (
    ReplayDiff,
    ToolCallRecord,
    compare_runs,
    tool_calls_from_events,
)
from kestrion.replay.evals import (
    EvalScorecard,
    JudgeVerdict,
    LLMJudge,
    build_provider,
    extract_initial_messages,
    golden_replay,
    human_interventions_from_events,
    run_eval,
    seed_approvals_from_events,
)
from kestrion.replay.recorded import RecordedLLMProvider, ReplayExhaustedError

__all__ = [
    "EvalScorecard",
    "JudgeVerdict",
    "LLMJudge",
    "RecordedLLMProvider",
    "ReplayDiff",
    "ReplayExhaustedError",
    "ToolCallRecord",
    "build_provider",
    "compare_runs",
    "extract_initial_messages",
    "golden_replay",
    "human_interventions_from_events",
    "run_eval",
    "seed_approvals_from_events",
    "tool_calls_from_events",
]
