# AGENTS.md — Guidance for AI Coding Agents

Kestrion is a durable-execution-first framework for building production AI agents, published on
PyPI. The canonical version lives in `pyproject.toml` (single source of truth);
`src/kestrion/_version.py` mirrors it and backs `kestrion.__version__`.

## Non-negotiable architecture rules

1. **State is derived, never mutated.** `AgentState` is only derived by `Engine._fold` from the
   immutable event log. Never mutate state fields directly outside the engine.
2. **Protocols, not inheritance.** `CheckpointStore` and `LLMProvider` are `typing.Protocol`
   classes — satisfy them structurally; no base classes, no import-time coupling.
3. **`core/` depends on nothing above it.** No imports from `store/`, `agent/`, or `llm/` inside
   `core/`. Dependencies flow downward only.
4. **All tool calls funnel through `Engine.call_tool`.** Never call `Tool.call()` directly —
   that method is the enforcement point for approval gates.
5. **Honesty over aspiration.** The README's "Known gaps" section must stay accurate. Never
   claim a feature is live-verified unless a test proves it.

## Commands

```bash
pip install -e ".[dev]"                     # setup
ruff check src/ tests/                      # lint (CI gate)
mypy src/kestrion --ignore-missing-imports  # types (CI gate)
pytest tests/ -v                           # full suite (fast, hermetic, 60% coverage gate)
scripts/ci_check.sh                        # mirrors GitHub CI exactly
```

Live tests auto-skip without local services: Ollama tests need `ollama serve`; Postgres tests
need `POSTGRES_DSN`.

## Conventions

- Python >= 3.10; ruff line-length 100; Google-style docstrings; Conventional Commits
  (`feat:`, `fix:`, `docs:`, `chore:`, ...).
- Every new feature ships with tests and a CHANGELOG entry under `[Unreleased]`.
- Docs live in `docs/` (mkdocs-material; `mkdocs serve` to preview).
- `internal/`, `ex-projects/`, and `test-project/` are git-ignored local working material — do not
  commit them. `roadmap.md` is tracked — keep it accurate when plans change.
- Release: publish a GitHub Release from a `vX.Y.Z` tag; that triggers the PyPI publish
  workflow (trusted publishing — no tokens).

