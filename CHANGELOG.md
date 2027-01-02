# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
(pre-1.0, so the public API may still shift between minor versions).

## [Unreleased]

### Added
- **Replay-based evals: golden replay + shadow evals** — the event log every run already produces is now a testing superpower. `kestrion replay <run_id> --file agent.py` re-executes a recorded run with every LLM call served from the recorded `LLM_CALL_COMPLETED` events (`kestrion.replay.RecordedLLMProvider`): zero live model calls, zero cost, fully deterministic — and it exits 1 on any drift in status, tool trajectory, tool results, or final output, so agent regressions gate CI like ordinary code. `kestrion eval <run_id> --file agent.py --model PROVIDER:MODEL [--judge PROVIDER:MODEL]` re-runs the original prompt through a new model (shadow eval), diffs the trajectory deterministically (`compare_runs`), and optionally has an LLM judge interpret the diff into a scorecard with verdict/scores/rationale — judge output degrades to `inconclusive`, never a crash or an invented score. Human decisions are replayed honestly: a re-run pauses at the same approval/input gates and re-applies the original's recorded decisions in order (role-accurate, pause/resume-rhythm-preserving — pre-seeding would desync the recording); a gate the original never answered still pauses the re-run and surfaces as divergence. Both re-runs are themselves normal durable runs in the store, inspectable with `kestrion trace`. New `Agent.rebind(provider=, store=)` swaps an agent's runtime in place (provider, store, loop node) — the hook replay/evals bind through, also useful for model hot-swapping. New tests in `tests/unit/test_replay.py` (23, including 5 CLI subprocess end-to-ends); new modules `kestrion.replay.{recorded,diff,evals}` and `kestrion.cli.replay`.
- **Event subscriptions and webhooks (#8)**: `Engine.subscribe(event_type, handler)` / `Agent.on(...)` fire user handlers as events are appended to a run's log — the `on(approval pause) -> send_slack_message()` pattern, e.g. `engine.subscribe(EventType.HUMAN_INTERVENTION, notify_slack)` or `subscribe("*", ...)` for every event. Delivery semantics are explicit and tested: sync handlers run inline; async handlers run as strongly-referenced tracked tasks (not fire-and-forget — the #26 bug class) and the engine drains them before returning at every natural boundary (run completion, approval/input pause, expiry, `approve_pending_tool`, `provide_input`), so side effects like webhook deliveries are postconditions of the call that produced the event. Handler exceptions are isolated — logged and never propagated into the run. `kestrion.webhooks.WebhookForwarder` posts events as JSON to any HTTP endpoint using only the stdlib (urllib in a worker thread); `Engine.fork()` deliberately does not re-notify subscribers for replayed history. New tests in `tests/unit/test_subscriptions.py`.
- **Dashboard Phase 1 hardening (performance under load)**: `kestrion dashboard` now serves over `ThreadingHTTPServer`, so one slow request (e.g. a large run export) can no longer block every other API call. `/api/runs` is paginated (`?limit=&offset=`, default 100, server-side cap 500) and returns an envelope `{runs, total, limit, offset}` instead of the whole store; event counts are scoped to the requested page rather than aggregating the entire events table per request. The sidebar grows a "Load more (N of M loaded)" control that merges pages by `run_id`. WebSocket live streaming now reconnects with exponential backoff (1s doubling, capped at 15s), shows an explicit "RECONNECTING…" indicator state, and re-fetches the runs list and open run on reconnect so events emitted during the drop-out gap aren't silently missed; stale sockets no longer schedule duplicate reconnects.

### Fixed
- **Dashboard state-at-seq endpoint 404**: the timeline "inspect state at seq" feature requests `/api/runs/<id>/state?seq=N`, but the server only routed the legacy `/state/seq?seq=N` shape — the current shape returned 404 and the feature silently failed. Both shapes now route, with robust `parse_qs` handling (previously a malformed query raised instead of a clean 400).
- **OpenAI provider crash on malformed tool-call JSON**: `OpenAIProvider.complete` called `json.loads` on tool-call arguments bare — one truncated or empty `arguments` payload (common when a response is cut off by `max_tokens`, or for no-arg tools) crashed the entire run. It now recovers the same way `OllamaProvider` already does: the call is surfaced with empty arguments plus a visible note so the model can see the failure and retry, instead of an unhandled exception taking down the run. Also emits a synthetic id (`openai_call_N`) when an OpenAI-compatible endpoint omits the call id.
- **Ollama tool results now carry `tool_name`**: `OllamaProvider` sent tool-result messages as `{"role": "tool", "content": ...}` only. Newer Ollama servers require `tool_name` on tool messages to route the result back to the originating tool; the provider now resolves it from the preceding assistant message's tool calls (no core type change — `Message` still carries only `tool_call_id`), and omits it gracefully when the call id is unknown.
- **Headless-Linux import safety for `kestrion.tools`**: `tools/os.py` only caught `ImportError` around the optional pyautogui import, but pyautogui raises `KeyError: 'DISPLAY'` at import time on headless Linux — which crashed the entire `kestrion.tools` package import (and test collection on headless CI runners). The guard now catches any import-time exception; the package imports cleanly, and `OSToolkit()` still raises its clear "install kestrion[os]" error at construction time.

## [0.8.1] - 2027-01-02

### Fixed
- **MCP SDK 2.x compatibility pin**: the `mcp` extra now resolves to `mcp>=1.5.0,<2`. The MCP SDK's 2.x line is a breaking rename release (`FastMCP` → `MCPServer`, `streamablehttp_client` → `streamable_http_client`, `Tool.inputSchema` → `input_schema`), and Kestrion's live-verified MCP client/server are written against the 1.x API surface — with 2.x installed, `kestrion.mcp.server` fails at import and the stdio transport crashes at teardown. All 13 MCP tests pass against `mcp 1.30.0` (latest 1.x, alongside current `anyio 4.14`). Migrating to the 2.x SDK is now tracked on the roadmap.

## [0.8.0] - 2027-01-01

### Added
- **First-Class Pydantic Model Support for `@tool` (#11)**: Native `pydantic.BaseModel` support for tool parameters. `@tool` automatically generates OpenAPI-compliant JSON schemas with field constraints (`ge`, `le`, `regex`, `Field(description=...)`) and deserializes incoming arguments into validated model instances with automatic error feedback to the model.
- **Live WebSocket Dashboard with Interactive Trace DAG (#14, #15)**: Modern real-time web dashboard (`kestrion dashboard`) with WebSocket streaming connection. Features interactive visual DAG state-machine rendering (`__entry__` ➔ `__llm__` ➔ `__tools__`), branching universe visualizer, and step-by-step token and cost telemetry.
- **OpenTelemetry GenAI Semantic Conventions**: Upgraded `OpenTelemetryProvider` in `kestrion.telemetry` to conform with official OpenTelemetry GenAI Semantic Conventions (`gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`, `gen_ai.tool.name`, `gen_ai.workflow.name`) with error type tagging while maintaining backward compatibility.
- **Enterprise Structured JSON Logging (`kestrion.observability`)**: Added `JSONLogFormatter`, `StructuredLoggerProvider`, and `configure_structured_logging` producing clean NDJSON logs for Datadog, CloudWatch, Splunk, and Loki with zero external dependencies and automatic duration measurement (`duration_ms`).
- **Composite Telemetry & Multi-Provider Support**: Added `CompositeTelemetryProvider` and updated `Agent(telemetry=[...])` to accept a list of telemetry providers to fan out events across OTel and structured logs simultaneously.
- **`@deprecated` decorator (`kestrion.core.compat`)**: Decorator for graceful API migrations emitting `DeprecationWarning` or `FutureWarning` on first call with auto-annotated docstrings.
- **`AgentState.model_dump()`**: Pydantic-compatible serializer method alias on `AgentState` dataclass for seamless integration with FastAPI, Pydantic, and dashboard components.
- **PEP 561 `py.typed` packaging**: Shipped type marker in wheel distributions so downstream consumers get full type-checking support.
- **Local CI runner (`scripts/ci_check.sh`)**: One-command runner mirroring GitHub Actions CI pipeline (ruff, mypy, pytest with coverage gate).
- **Unit test suite expansion**: Added test suites for `compat.py`, `vercel.py` streaming adapter, FastMCP server branches, structured logging, pydantic tools, dashboard templates, and OTel GenAI conventions (210+ tests passing).
- **`kestrion.__version__`**: the package now exposes its version at import time via `kestrion._version`.

### Fixed
- **Engine, Scheduler, Sandbox, and Provider Hardening (#18-#25)**: Resolved core edge cases including graceful sandbox cleanup, tool schema resolution edge cases, and provider timeout propagation.
- **Stale version metadata**: `kestrion._version` and the CLI `--version` fallback were stuck at `0.6.0`; both now report `0.8.0`. The CLI version test no longer hardcodes a version string, so version bumps can't break CI.
- **CI type-check hygiene**: fixed 9 pre-existing `mypy` errors in `cli/dashboard.py` (optional `websockets` fallback imports, `ws_info` dict typing) and `agent/decorators.py` (Pydantic `model_validate` typing), so the `mypy` CI gate passes cleanly.
- **Stable lint gate**: pinned `[tool.ruff.lint]` in `pyproject.toml` to ruff's long-standing default rule set (`E4,E7,E9,F`). Newer ruff releases expanded the default selection, which is what had been breaking the `Lint (ruff)` CI step on every push; the gate is now deterministic across ruff upgrades. Adopting the newer rule families (`I`, `UP`, `B`, `S`, ...) is a deliberate follow-up.

## [0.7.1] - 2026-10-11

### Fixed
- **Critical runtime bug in `kestrion serve`**: `websockets.server.serve` was removed in websockets v14+. Updated to `websockets.asyncio.server.serve`.
- **Bare `except` in `SQLiteEpisodicMemoryStore`**: Replaced with specific `except (json.JSONDecodeError, ValueError)` to avoid silently swallowing `KeyboardInterrupt` and other system exceptions.
- **Undefined name `Any` in `Engine.fork()`**: Added missing `from typing import Any` import in `engine.py` (F821 — would crash at import time if `fork()` was called directly).
- **Deprecated `typing.AsyncGenerator`** in `vercel.py`: Updated to `collections.abc.AsyncGenerator` per Python 3.10+ guidance.
- Removed 8 unused imports across `multiverse/__init__.py`, `episodic_memory.py`, `memory_toolkit.py`, `middleware.py`, and `dashboard.py`.
- Fixed E701 (multiple statements on one line) in `core/nodes.py`.
- Updated `pyproject.toml` development status from Alpha → Beta.

## [0.7.0] - 2026-08-07

### Added
- **Cross-Run Episodic Memory**: Added `SQLiteEpisodicMemoryStore` backed by SQLite FTS5 for full-text search. Agents can save and retrieve long-term facts (`MemoryFact`) across separate conversation runs via `MemoryToolkit` (`save_memory`, `search_memory` tools). Zero external dependencies.
- **Computer-Use / Desktop Automation**: Added `OSToolkit` (`kestrion[os]`) wrapping `pyautogui` and `Pillow`. Agents can take screenshots, click, type, drag, and automate any desktop app using vision.
- **Real-Time Streaming Server**: Added `kestrion serve <agent.py>` CLI command that runs an agent behind a WebSocket server, broadcasting every engine event to connected clients in real-time — zero polling.
- **Multi-Verse Execution**: Added `MultiverseAgent`, `UniverseConfig`, `LLMJudge`, `FirstCompletedJudge`, and `LowestCostJudge`. Agents can fork into N parallel universe branches (each a real, durable, independently-resumable run), let them race or explore different reasoning strategies, and collapse the multiverse to the best result via a configurable judge strategy. Built on `Engine.fork()` — each branch is stored in the same event log and viewable in the dashboard.

### Fixed
- Fixed `SummarizationNode` crash when a message's `content` field is `None` — now safely coerces to empty string.

## [0.6.0] - 2026-08-07

### Added
- **Data Loss Prevention (PII Redaction)**: Added `PIIRedactionMiddleware` to automatically intercept and scrub sensitive data (SSN, Credit Cards, etc.) before sending it to external LLMs, with a two-way vault system for local tool execution.
- **Retrieval-Augmented Generation (RAG)**: Added `RAGToolkit` and `VectorStore` integrations, including a default `ChromaVectorStore` for native vector search capabilities.
- **Secure Code Execution Sandbox**: Added `CodeSandboxToolkit` providing Docker-isolated workspaces for agents to safely generate and execute Python code without host access.

### Fixed
- Fixed **BUG-004** and **BUG-005**: `Engine.fork()` no longer crashes on list-slicing sequence mismatch. It explicitly queries database sequence boundaries (`events_up_to`), fully supporting concurrent runs and gap sequences (e.g. from deleted dashboard runs). (Ported from 0.4.0)

## [0.5.0] - 2026-07-23

### Added
- **Browser Automation Agent**: Added `kestrion[browser]` extra containing `BrowserToolkit`, a stateful wrapper around Microsoft Playwright allowing agents to natively navigate websites, click elements, extract DOM text, and take screenshots using Vision blocks.
- **Generative UI / Vercel AI SDK Adapter**: Added `kestrion.adapters.vercel.stream_to_vercel`, a streaming engine adapter that intercepts background agent events and yields them via the Vercel Data Stream Protocol. Connects Kestrion directly to Next.js UI components.

## [0.4.0] - 2026-07-23

### Added
- **Swarm Routing (`SupervisorNode`)**: Dynamically route user intents to specialized agents using LLM classification.
- **Dynamic Tool Discovery (`ToolRegistry`)**: Agents can search and load required tools on the fly during a run.
- **Interactive Playground Builder**: A visual Drag-and-Drop builder in the Web Dashboard (`/playground`) that exports architectures directly to Kestrion Python code.

### Fixed
- Fixed **BUG-004** and **BUG-005**: `Engine.fork()` no longer crashes on list-slicing sequence mismatch. It explicitly queries database sequence boundaries (`events_up_to`), fully supporting concurrent runs and gap sequences (e.g. from deleted dashboard runs).
- Fixed **BUG-011**: Resolved weak MD5 hash vulnerability flags in Bandit security scanners for cache key generation.

## [0.3.0] - 2026-07-18

### Added
- **Enterprise Secret Management (`SecretProvider`)**: Inject credentials safely via `EnvVarSecretProvider` or custom classes without leaking into the durable database or event log.
- **Advanced Context Window Management (`SummarizationNode`)**: Bounded database blob growth via O(1) serialization overhead. `AgentState.history` cleanly truncates older turns and saves a summary marker directly in the engine event loop.
- **Human-in-the-Loop Input (`ask_human`)**: Built-in tool that pauses the run to collect text input from the user. Includes `Agent.provide_input()` and `Engine.provide_input()` APIs.
- **PostgreSQL Checkpoint Store**: Added `PostgresCheckpointStore` for production-grade, distributed state persistence. Enabled by passing a `postgres://` connection string.
- **OpenTelemetry Integration**: Added `OpenTelemetryProvider` to emit nested spans for agent runs, LLM calls, and tool execution.
- **Vision / Multi-modal Support**: Native processing of `TextBlock` and `ImageBlock` types inside agent event loops and provider mappings (Anthropic, OpenAI, Ollama).
- **Time-Travel Debugging (Forking)**: Added the `fork` command to clone agent runs from a specific event sequence for debugging.
- **CLI Interactive & Chat Dashboard**: Built REPL terminal chat (`kestrion chat`), Live Chat UI in the visual dashboard, and interactive trace visualization (Mermaid flowchart diagrams in both CLI and dashboard).
- New `InputRequired` and `InvalidToolInputError` exceptions in `kestrion.core.errors`.
- Interactive demo script: `examples/ask_input_demo.py`.

### Fixed
- `_FunctionTool.call()` now filters out injected internal kwargs (`_state`) before invoking the wrapped function, preventing `TypeError` on tools that don't accept `**kwargs`.
- `ApprovalRequired.kwargs` no longer leaks non-serializable `AgentState` objects into checkpoint storage.
- Relaxed flaky text assertions in `test_live_ollama_agent.py` that depended on exact LLM output.

## [0.2.2] - 2026-07-06

### Added
- **MCP client & server integration**: Full two-way support for the Model Context Protocol. You can now use tools from external MCP servers and expose Kestrion agents as MCP servers.
- **Memory / Context Compaction**: Automatically summarize older conversation turns to stay within context windows.
- **Multi-Agent Handoff**: `Agent.as_handoff_target()` enables full conversation transfer to specialized agents.
- **Sub-agents**: Delegate tasks to child agents.
- **Parallel Tool Calls**: Concurrent execution of tools requested by the model in a single turn.
- **Time-boxed Approvals**: Set deadlines for approvals before the run expires.
- **Web Dashboard**: Run `kestrion dashboard` for a visual debugging experience.
- Refactored `Agent.approve()` to use the Engine API properly instead of hand-rolled workarounds.

### Fixed
- Fixed Anthropic/OpenAI alternating-role violations during memory compaction.
- Fixed premature `RUNNING` status transitions in the dashboard approval workflow.

## [0.1.0] - 2026-06-25

### Added

- Core execution engine: event-sourced state, checkpointing, approval gating
- `@tool` / `Agent` decorator API with automatic JSON-schema generation from
  function signatures
- Three LLM providers behind one protocol: Anthropic, OpenAI, Ollama
- SQLite-backed `CheckpointStore`
- `examples/kubectl_agent` worked example (pause-on-approval, resume-after-restart)
- 35 passing tests across engine, types, and store

## [0.0.1] - 2026-06-25

- Initial PyPI placeholder release