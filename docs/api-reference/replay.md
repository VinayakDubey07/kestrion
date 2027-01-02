# Replay & Evals

Re-run recorded runs as tests. The event log every run already produces is a complete,
durable transcript — these modules turn it into a regression suite:

- **Golden replay** (`RecordedLLMProvider` + `golden_replay` / `kestrion replay`):
  re-execute a recorded run with every LLM call served from the log. Zero live models,
  zero cost, deterministic; any drift in status, tool trajectory, tool results, or final
  output fails the replay.
- **Shadow eval** (`run_eval` / `kestrion eval`): re-run the original prompt through a
  new model, diff deterministically, then optionally have an LLM judge interpret the
  diff into a scorecard — verdict, fidelity/quality scores, rationale.

Human decisions are replayed honestly: a re-run pauses at the same approval/input gates
and re-applies the original's recorded decisions in order, preserving the exact
pause/resume rhythm the recording was produced in.

::: kestrion.replay.recorded

::: kestrion.replay.diff

::: kestrion.replay.evals
