# API Reference

This page is hand-curated so it's useful immediately, even before running the generator below.
Each linked page (once generated) pulls its content directly from the real source docstrings —
every class and method here has the same documentation you'd see reading the source code.

## Generating the full reference

This reference is built with [mkdocs](https://www.mkdocs.org/) and
[mkdocstrings](https://mkdocstrings.github.io/). Not yet wired into CI — run locally:

```bash
pip install mkdocs mkdocs-material "mkdocstrings[python]"
mkdocs serve   # http://127.0.0.1:8000, live-reloads on docstring changes
# or: mkdocs build   # static site in site/
```

This requires `mkdocs.yml` at the repo root (see below) and reads docstrings directly from
`src/kestrion/` — there is no separate reference content to keep in sync by hand; if the
docstrings are accurate, the generated reference is accurate.

## Core (`kestrion.core`)

The execution engine and its data contracts — see [Architecture](../architecture.md) for the full
design rationale, this is the API surface itself.

- `kestrion.core.types.Event` — the immutable unit of the event log
- `kestrion.core.types.AgentState` — derived state; `to_dict()`/`from_dict()` for checkpoint
  serialization
- `kestrion.core.types.Checkpoint` — a point-in-time `AgentState` snapshot
- `kestrion.core.types.CheckpointStore` — the storage Protocol
- `kestrion.core.types.ToolSpec` — `requires_approval` (`bool | str | list[str]`),
  `approval_timeout_seconds`, `required_roles()`
- `kestrion.core.types.Tool` / `ToolResult` — the tool contract every `@tool` function and
  `MCPTool` satisfies
- `kestrion.core.engine.Engine` — `start()`, `resume()`, `call_tool()`, `check_approval()`,
  `record_approval()` (static), `provide_input()`, `subscribe()` / `drain_subscribers()`
  (event reactivity — see below)
- `kestrion.core.engine.ApprovalRequired` / `InputRequired` / `RunExpiredError` — control-flow
  exceptions raised by the engine, not meant to be caught by ordinary application code except at
  the top level

- `kestrion.core.subscriptions.SubscriberRegistry` — the matching engine behind
  `Engine.subscribe()`: exact-type handlers first, then `"*"` wildcard handlers, in
  subscription order
- `kestrion.webhooks.WebhookForwarder` — stdlib-only HTTP delivery for events; subscribe it
  directly, e.g. `engine.subscribe(EventType.HUMAN_INTERVENTION, WebhookForwarder(url))`.
  Async handler tasks are drained before the engine call returns; handler failures are
  isolated from the run

## Replay & evals (`kestrion.replay`)

- `kestrion.replay.RecordedLLMProvider` — serves LLM responses recorded in a run's event
  log, in order; golden replay runs with zero live model calls
- `kestrion.replay.golden_replay` / `kestrion.replay.run_eval` — orchestrations; the CLI
  commands `kestrion replay` / `kestrion eval` wrap them
- `kestrion.replay.compare_runs` / `ReplayDiff` — the deterministic structural diff
  (status, tool trajectory, tool results, final output, tokens, cost)
- `kestrion.replay.LLMJudge` / `EvalScorecard` — the optional LLM-as-judge layer,
  kept explicitly separate from the deterministic diff
- `Agent.rebind(provider=, store=)` — swap a constructed agent's runtime in place; the
  hook replay/evals bind through

## Agent (`kestrion.agent`)

The ergonomic, user-facing layer built on top of `core`.

- `kestrion.agent.decorators.tool` — turns a function into a `Tool` via signature introspection
- `kestrion.agent.tools.ask_human` — built-in tool that pauses the run to collect text input from
  a human; raises `InputRequired`
- `kestrion.agent.agent.Agent` — `run()`, `run_with_history()`, `resume()`, `approve()`,
  `provide_input()`, `on()`, `as_tool()`, `as_handoff_target()`
- `kestrion.agent.agent.SubAgentTool` — delegation (parent stays in control); returned by
  `Agent.as_tool()`
- `kestrion.agent.agent.HandoffTool` / `HandoffCompleted` — full conversation transfer; returned by
  `Agent.as_handoff_target()`

## LLM providers (`kestrion.llm`)

- `kestrion.llm.base.LLMProvider` — the Protocol every provider satisfies
- `kestrion.llm.base.ContentBlock`, `TextBlock`, `ImageBlock` — types for native multimodal inputs
- `kestrion.llm.base.Message`, `LLMResponse`, `ToolCallRequest` — normalized types shared across
  providers
- `kestrion.llm.anthropic_provider.AnthropicProvider`
- `kestrion.llm.openai_provider.OpenAIProvider`
- `kestrion.llm.ollama_provider.OllamaProvider` — the only provider live-verified end to end; see
  the README's Known Gaps for what that means for the other two
- `kestrion.llm.middleware.PIIRedactionMiddleware` — Data Loss Prevention wrapper that scrubs
  PII from messages before they reach the external provider, with a two-way vault for restoring
  original values in tool call arguments

## MCP (`kestrion.mcp`)

- `kestrion.mcp.client.MCPClient` — `stdio()`, `http()`, `list_tools(requires_approval=[...])`
- `kestrion.mcp.client.MCPTool` — wraps one MCP-advertised tool as a Kestrion `Tool`
- `kestrion.mcp.server.serve_agent` — exposes a Kestrion `Agent` as a real MCP server

## Storage (`kestrion.store`)

- `kestrion.store.sqlite_store.SQLiteCheckpointStore` — SQLite persistence backend
- `kestrion.store.postgres_store.PostgresCheckpointStore` — production PostgreSQL persistence backend
- `kestrion.store.memory_store.MemoryCheckpointStore` — transient in-memory store for unit tests

## Telemetry (`kestrion.telemetry`)

- `kestrion.telemetry.otel.OpenTelemetryProvider` — telemetry provider that exports traces/spans for runs, steps, LLM queries, and tool executions to OpenTelemetry compatible backends

## Scheduler (`kestrion.scheduler`)

- `kestrion.scheduler.pipeline.Pipeline` — DAG-based async coordinator for multi-agent workflows
- `kestrion.scheduler.worker_pool.WorkerPool` — execution queue with worker-level constraints
- `kestrion.scheduler.rate_limiter.TokenBucketRateLimiter` — rate limit adapter for vendor APIs