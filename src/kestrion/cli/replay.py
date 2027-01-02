"""
`kestrion replay` and `kestrion eval` — replay-based evals from the CLI.

Both commands re-execute a RECORDED run (from the store) through an agent
script and report the divergence:

- `kestrion replay <run_id> --file agent.py` re-runs with every LLM call
  served from the recorded event log (golden replay): no live model, no
  cost, deterministic. Exit code 0 = identical, 1 = drift, 2 = error.
  Built for CI: a green `kestrion replay` is a behavioral regression test
  for the whole agent.

- `kestrion eval <run_id> --file agent.py --model ollama:qwen3.5:9b`
  re-runs the original prompt through a NEW model (shadow eval), diffs
  the trajectory deterministically, and optionally asks a judge model
  to interpret the diff. Exit code 0 = equivalent/improved, 1 =
  regression, 2 = inconclusive or un-judged divergence, 3 = error.

Both re-runs are themselves normal durable runs in the same store —
inspectable with `kestrion trace` like any other.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from kestrion.agent.agent import Agent


def _resolve_store_path(args: argparse.Namespace) -> Path:
    """Same convention as trace/fork: --store is a SQLite file path,
    defaulting to kestrion_runs.db, with agent_runs.db as fallback."""
    db_path = Path(args.store or "kestrion_runs.db")
    if not db_path.exists() and not args.store and Path("agent_runs.db").exists():
        db_path = Path("agent_runs.db")
    if not db_path.exists():
        print(f"error: database file '{db_path}' not found", file=sys.stderr)
        raise SystemExit(2)
    return db_path


def _load_agent_from_file(path: Path) -> Agent:
    """
    Exec an agent script and return the Agent instance it defines: a
    top-level ``agent`` variable if present, else the first Agent in
    module scope. Replay needs the agent's real tools — they are code,
    and code can only come from a script, never from the event log.
    """
    if not path.exists():
        print(f"error: {path} not found", file=sys.stderr)
        raise SystemExit(2)

    spec = importlib.util.spec_from_file_location("__kestrion_replay_agent__", path)
    if spec is None or spec.loader is None:
        print(f"error: could not load {path}", file=sys.stderr)
        raise SystemExit(2)

    sys.path.insert(0, str(path.parent.resolve()))
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except SystemExit:
        pass
    except Exception as exc:
        print(f"error loading {path}: {exc}", file=sys.stderr)
        raise SystemExit(2)

    agent = None
    if isinstance(getattr(module, "agent", None), Agent):
        agent = module.agent
    else:
        for value in vars(module).values():
            if isinstance(value, Agent):
                agent = value
                break
    if agent is None:
        print(
            f"error: no Agent instance found in {path}. Define one at module "
            "level (e.g. `agent = Agent(...)`); replay needs the agent's real tools.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return agent


def _prompt_messages(args: argparse.Namespace) -> list[dict[str, Any]] | None:
    if args.prompt:
        return [{"role": "user", "content": args.prompt}]
    return None


# ---------------------------------------------------------------------------
# kestrion replay — golden replay
# ---------------------------------------------------------------------------

def cmd_replay(args: argparse.Namespace) -> int:
    from kestrion.replay import golden_replay
    from kestrion.store.sqlite_store import SQLiteCheckpointStore

    db_path = _resolve_store_path(args)
    agent = _load_agent_from_file(Path(args.file))
    store = SQLiteCheckpointStore(path=str(db_path))

    async def _run():
        return await golden_replay(
            agent, store, args.run_id, prompt_messages=_prompt_messages(args)
        )

    try:
        diff = asyncio.run(_run())
    except Exception as exc:
        print(f"error during replay: {exc}", file=sys.stderr)
        if args.verbose:
            import traceback

            traceback.print_exc()
        return 2

    if getattr(args, "json", False):
        print(json.dumps(diff.to_dict(), indent=2, default=str))
    else:
        print(f"Golden replay of {args.run_id!r} -> {diff.replayed_run_id!r}")
        print(diff.render())
        print()
        print("PASS: replay is identical to the recording." if diff.identical
              else "FAIL: replay diverged from the recording.")

    return 0 if diff.identical else 1


# ---------------------------------------------------------------------------
# kestrion eval — shadow eval with judge
# ---------------------------------------------------------------------------

def cmd_eval(args: argparse.Namespace) -> int:
    from kestrion.replay import build_provider, run_eval
    from kestrion.store.sqlite_store import SQLiteCheckpointStore

    db_path = _resolve_store_path(args)
    agent = _load_agent_from_file(Path(args.file))
    store = SQLiteCheckpointStore(path=str(db_path))

    try:
        provider = build_provider(args.model)
        judge_provider = build_provider(args.judge) if args.judge else None
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    async def _run():
        return await run_eval(
            agent,
            store,
            args.run_id,
            provider,
            judge_provider=judge_provider,
            prompt_messages=_prompt_messages(args),
        )

    try:
        scorecard = asyncio.run(_run())
    except Exception as exc:
        print(f"error during eval: {exc}", file=sys.stderr)
        if args.verbose:
            import traceback

            traceback.print_exc()
        return 3

    if getattr(args, "json", False):
        print(json.dumps(scorecard.to_dict(), indent=2, default=str))
    else:
        report = scorecard.render_markdown()
        print(report)
        if args.out:
            Path(args.out).write_text(report + "\n")
            print(f"\nreport written to {args.out}")

    verdict = scorecard.verdict.verdict if scorecard.verdict else None
    if not scorecard.judged:
        # No judge: structural divergence alone is inconclusive for a
        # new model (different words can be equally correct).
        return 0 if scorecard.diff.identical else 2
    if verdict == "regression":
        return 1
    if verdict == "inconclusive":
        return 2
    return 0


# ---------------------------------------------------------------------------
# Argument parsing (wired into cli/main.py's build_parser)
# ---------------------------------------------------------------------------

def register_subparsers(sub: Any) -> None:
    p_replay = sub.add_parser(
        "replay",
        help="golden-replay a recorded run: zero live model calls, "
        "deterministic; exit 1 on drift",
        description=(
            "Re-execute a recorded run with every LLM call served from the "
            "event log. No model is contacted. Any divergence in trajectory "
            "or output means code, tools, or prompts drifted since the "
            "recording — CI can gate on the exit code."
        ),
    )
    p_replay.add_argument("run_id", help="the recorded run to replay")
    p_replay.add_argument("--file", required=True, help="path to the agent Python file (provides the tools)")
    p_replay.add_argument("--store", help="path to the SQLite database file (default: kestrion_runs.db)")
    p_replay.add_argument("--prompt", help="override the replay's initial prompt (default: the recorded run's)")
    p_replay.add_argument("--json", action="store_true", help="emit the diff as JSON")
    p_replay.add_argument("-v", "--verbose", action="store_true", help="show full tracebacks on error")

    p_eval = sub.add_parser(
        "eval",
        help="shadow-eval a recorded run against a new model, with optional LLM judge",
        description=(
            "Re-run the recorded run's prompt through a new model (--model "
            "PROVIDER:MODEL), diff the trajectory deterministically, and "
            "optionally have a judge model interpret the diff (--judge "
            "PROVIDER:MODEL). Exit codes: 0 = equivalent/improved, "
            "1 = regression, 2 = inconclusive, 3 = error."
        ),
    )
    p_eval.add_argument("run_id", help="the recorded run to evaluate against")
    p_eval.add_argument("--file", required=True, help="path to the agent Python file (provides the tools)")
    p_eval.add_argument("--model", required=True, help="new model to evaluate, e.g. ollama:qwen3.5:9b")
    p_eval.add_argument("--judge", help="judge model for the diff, e.g. ollama:qwen3.5:9b (default: no judge)")
    p_eval.add_argument("--store", help="path to the SQLite database file (default: kestrion_runs.db)")
    p_eval.add_argument("--prompt", help="override the eval's initial prompt (default: the recorded run's)")
    p_eval.add_argument("--out", help="write the markdown scorecard to this file")
    p_eval.add_argument("--json", action="store_true", help="emit the scorecard as JSON")
    p_eval.add_argument("-v", "--verbose", action="store_true", help="show full tracebacks on error")
