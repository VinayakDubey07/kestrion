# Kestrion — Roadmap (Next 3 Months)

**Baseline:** `v0.8.0`, live on PyPI. Core engine, `Agent`/`@tool` API, 3 LLM
providers (Ollama live-verified; Anthropic/OpenAI doc-verified only), a live-verified MCP client
and server, and all 25 agentic features (approval chains, timeouts, parallel tool calls, sub-agents, multi-agent handoff, memory compaction, human-in-the-loop input, secret management, advanced context window management, native vision/multi-modal support, swarm routing, dynamic tool discovery, visual playground builder, browser automation, Generative UI streaming, secure code sandboxing, JSON mode / structured outputs, Retrieval-Augmented Generation / RAG, Data Loss Prevention / PII Redaction, Cross-Run Episodic Memory, Computer-Use Desktop Automation, Real-Time Streaming Server, Multi-Verse Execution, first-class Pydantic tool schemas, and the live WebSocket trace-DAG dashboard)
are built and tested.

> **Status (v0.8.0):** everything in Months 1–3 below shipped — multi-agent handoff, `Agent.approve()`,
> the MCP server side, `core/errors.py`, the docs folder, the DAG scheduler (Option A), and the CLI +
> `kestrion deploy` (Option B). The only open item from this plan is **real-API-key smoke verification
> for Anthropic/OpenAI**. Current work is the "Next Candidate Features — Month 4+" list at the bottom.

**Pace assumption:** weekday evenings + weekend mornings, ~10-13 hrs/week — the same pace
established in the original build plan. Each month below is sized to that, not to an idealized
full-time pace. If GATE exam prep intensifies, the items marked **(compressible)** are the ones to
cut or push first — everything else either fixes a known gap honestly disclosed in the README or
is foundational for what comes after it.

This roadmap is intentionally narrower than the original 9-phase build plan — it picks the subset
of that plan, plus the agentic features added mid-project, that's realistic to actually finish in
12 weeks, not everything that's theoretically left.

---

## Month 1 — Close out the agentic feature set, fix the recurring process gap

**Goal:** finish what's already in motion before starting anything new. Two features are mid-sequence;
finishing them is higher leverage than starting fresh work.

### Week 1-2: Feature 5 — Multi-agent handoff
- Design: distinguish handoff (conversation fully transfers, original agent doesn't resume control)
  from the sub-agent pattern already built (delegation, parent stays in charge)
- Build + test against the same rigor as Features 1-4: a real regression run against all 75
  existing tests before any new code is considered done
- Update `docs/concepts/` with a new doc distinguishing sub-agents vs. handoff, since the two are
  easy to conflate and both now exist

### ~~Week 2-3: Feature 6 — Memory / context compaction~~ **(BUILT)**
- ~~Deliberately last in the original 6-feature sequence because it touches the same `_messages`/`scratch` state everything else depends on.~~
- Solved by implementing `SummarizationNode` and `EventType.CONTEXT_COMPACTED` in the core engine `_fold` function to permanently bound storage overhead!

### Week 4: `Agent.approve()` — stop being a stub
- Every approval-flow example/test currently hand-rolls `Engine.record_approval` +
  manual checkpoint save. This is the most-repeated piece of boilerplate in the whole codebase at
  this point — worth fixing now that the chain/timeout/sub-agent approval shapes are all final
- Needs a real persistence decision: where does an "approval was granted" fact live before
  `resume()` is called — same store, a side table, or does `approve()` just become a thin wrapper
  around the existing `record_approval` + `store.save()` pattern made into one call

**Exit criteria:** 6/6 agentic features built and tested. `Agent.approve()` is a real one-line
call, not a documented workaround. Full regression suite still green.

---

## Month 2 — Close the verification gaps, MCP server side

**Goal:** the two gaps that are about *trust*, not *features* — claims in the README that are
currently "implemented but unverified" become "verified," and the MCP story becomes two-directional.

### Week 5: Real API key verification for Anthropic and OpenAI **(compressible)**
- A single smoke test per provider, mirroring `test_smoke_ollama.py`'s pattern exactly: real API
  call, real agent run, auto-skip if no key is present (so CI doesn't require paid secrets)
- Low engineering risk, meaningful credibility gain — closes the most-repeated caveat in the
  README's "Known gaps" section
- If time is tight this month, this is the item to defer — it doesn't block anything else

### Week 6-7: `mcp/server.py` — expose a Kestrion Agent as an MCP server
- The other half of Phase 3, deferred since the MCP client work
- Concrete target: a Kestrion agent should be callable as a tool from Claude Code or Codex CLI
- Needs a real worked example, not just unit tests — wire this into the kubectl-over-SSH server
  from your own earlier work, the same "real server, not just a fixture" standard the MCP client
  was held to

### Week 8: `core/errors.py` — a real exception hierarchy
- Currently `ApprovalRequired` lives in `engine.py`; raw `ValueError`/`NotImplementedError` are
  raised elsewhere for missing checkpoints, bad store URLs, unimplemented approval persistence
- Define `KestrionError` as a base, with specific subclasses, so calling code can catch broadly or
  specifically — small, contained, improves the experience of anyone building on top of this
- `agent/graph.py` stays deferred — still not a capability gap (raw `Node` classes cover the same
  workflows today), lower priority than everything else this month. *(The stub file has since been
  removed; a fluent graph-builder API remains a candidate future improvement.)*

**Exit criteria:** every provider in the README's comparison table is either live-verified or
explicitly marked otherwise — no silent gaps. MCP works in both directions. Error handling is
consistent across the codebase, not ad hoc per module.

---

## Month 3 — Documentation completeness, then pick ONE production-readiness feature

**Goal:** a stranger should be able to clone the repo and get productive without asking questions
— and the most-requested remaining production feature gets at least a working first pass.

### Week 9: Finish the docs folder
- ~~`docs/index.md` — still empty~~ **(BUILT)** — the landing page now ties `getting-started.md`,
  the concept docs, and `architecture.md` together
- `docs/api-reference/` — generate from docstrings now (mkdocs + mkdocstrings, or similar), rather
  than hand-write — by month 3, the API surface is stable enough that this won't immediately go stale
- A concepts doc for parallel tool calls and one for sub-agents/handoff specifically — currently
  covered only inside `approval-gates.md` and the README, deserve their own pages given how much
  surface area they now represent

### Week 10-12: ONE of the following — not both, pick based on what's actually needed **(compressible: pick the smaller of the two if time is short)**
- **Option A — Scheduler (Phase 5 from the original plan):** rate-limited, concurrent execution
  across *multiple separate agent runs* sharing one provider quota (distinct from parallel tool
  calls within one run, which is already built). This is the harder, more valuable one for the
  "production-grade" claim.
- **Option B — CLI + `kestrion deploy` (Phase 6):** `kestrion init`, `kestrion run`,
  `kestrion deploy --target k8s`. Lower architectural risk, more visible/demoable result, plays to
  the Kubernetes background that's part of the project's differentiation story.

Decide between these at the start of month 3 based on which gap is getting asked about more — by
users, in issues, or in your own use of the project — rather than deciding now in the abstract.

**Exit criteria:** a stranger can clone the repo, follow `docs/getting-started.md` end to end with
no outside help, and the chosen Option A/B feature has its own passing test suite with the same
rigor every other feature in this project has had.

---

## Explicitly NOT in this 3-month window

Named here so scope creep has something to point at instead of silently expanding the roadmap
mid-quarter:

- A public docs *site* (vs. the docs *folder*, which Month 3 does address) — needs hosting/CI
  decisions that are a project of their own
- Public launch push (Show HN, etc.) — premature until the Month 3 exit criteria are met
- A 7th/8th agentic feature beyond the original 6 — resist adding new feature ideas until the
  existing 6 are fully done, verified, and documented

## Risk register

1. **Memory/context compaction (Month 1, weeks 2-3) is the single riskiest item on this roadmap** —
   flagged as architecturally trickier than the other features back when the original 6-feature
   sequence was planned. If it runs over, let it run over rather than rushing it; everything in
   Month 2 can shift a week without consequence.
2. **GATE exam prep timeline isn't visible from here** — if weekend-morning availability drops as
   the exam approaches, cut from the **(compressible)** items first, in order: real-API-key
   verification, then the Month 3 Option A/B feature. Don't cut the agentic-feature completion or
   the docs work — those are closer to "finishing what's started" than "new scope."
3. **Scope discipline matters more than speed here.** This project's strongest asset so far has
   been that every shipped feature is genuinely tested, not just claimed — the regression-suite
   discipline from Features 1-4 should continue, even if it means fewer features ship in 3 months
   than this document lists as a stretch goal.

---

## Month 4 & Beyond — The Next Horizon

Since we've moved significantly faster than the original 3-month pace, these are the high-leverage items up next:

1. ~~**Postgres-backed Storage (`store/postgres_store.py`)**~~ **(BUILT)**
   - Moving beyond SQLite for distributed, multi-worker deployments. The `CheckpointStore` protocol is already designed to swap this in seamlessly without touching the core engine.
2. ~~**OpenTelemetry (OTel) Exporters**~~ **(BUILT)**
   - ~~Automatically export Kestrion's rich event log (token counts, LLM costs, tool execution times) as standard OTel traces to Datadog, Honeycomb, or Jaeger.~~ Enabled via `telemetry/otel.py` and `OpenTelemetryProvider`.
3. ~~**Human-in-the-Loop "Ask for Input"**~~ **(BUILT)**
   - Built-in `ask_human` tool, `InputRequired` exception, `Engine.provide_input()` and `Agent.provide_input()` APIs. Live-verified with Ollama. Test: `tests/unit/test_human_input.py`.
4. ~~**Time-Travel Debugging & Run Forking**~~ **(BUILT)**
   - `kestrion fork <run_id> --at-seq <seq>` — branch off a past checkpoint, tweak the prompt or tool output, and replay without starting over.
5. ~~**Event Subscriptions & Webhooks**~~ **(BUILT)**
   - ~~A pub/sub mechanism to easily hook into engine events (e.g., `on("waiting_on_human") -> send_slack_message()`).~~ Implemented via `Engine.subscribe()` / `Agent.on()` with tracked-task delivery drained at every engine boundary (no fire-and-forget), handler error isolation, and the stdlib-only `kestrion.webhooks.WebhookForwarder` for HTTP delivery. Tests: `tests/unit/test_subscriptions.py`.
6. ~~**Token Streaming & Generative UI Adapter**~~ **(BUILT)**
   - ~~Yield events and tokens in real-time for chat UIs.~~ Implemented via `kestrion.adapters.vercel.stream_to_vercel` utilizing the Vercel Data Stream Protocol (`0:`, `8:`, `9:`, `d:`).
7. ~~**Vision / Multi-modal Support**~~ **(BUILT)**
   - ~~Expand the LLM protocol to support injecting images into the `AgentState` so agents can reason over screenshots and diagrams.~~ Implemented via `TextBlock` and `ImageBlock` classes and standard provider mappings.
8. ~~**Swarm Routing (Supervisor Node)**~~ **(BUILT)**
   - ~~Dynamically route conversations to specialized agents using LLM intent classification.~~ Implemented via `SupervisorNode` in `kestrion.core.nodes`.
9. ~~**Dynamic Tool Discovery**~~ **(BUILT)**
   - ~~Agents can dynamically search a `ToolRegistry` and load required tools on the fly during a run.~~ Implemented natively in `Agent` via `find_and_load_tool`.
10. ~~**Browser Automation Agent**~~ **(BUILT)**
   - ~~Allow Kestrion agents to browse the web autonomously.~~ Implemented natively via `BrowserToolkit` wrapping Playwright in `kestrion.tools.browser`.
11. ~~**Secure Code Sandboxing**~~ **(BUILT)**
   - ~~Run dynamically generated code safely in an isolated workspace.~~ Implemented via `CodeSandboxToolkit` with `subprocess` and `docker` modes.
12. ~~**Structured Outputs / JSON Mode**~~ **(BUILT)**
   - ~~Ensure LLM responses conform strictly to predefined JSON schemas or Pydantic models.~~ Implemented natively via the `output_schema` parameter in the `Agent` and `LLMProvider` abstractions.
13. ~~**Cross-Run Episodic Memory**~~ **(BUILT)**
   - ~~Agents can remember facts across separate conversation runs.~~ Implemented via `SQLiteEpisodicMemoryStore` (FTS5 full-text search, zero external dependencies) and `MemoryToolkit` (`save_memory`, `search_memory`).
14. ~~**Computer-Use / Desktop Automation**~~ **(BUILT)**
   - ~~Allow Kestrion agents to control a desktop GUI.~~ Implemented via `OSToolkit` wrapping `pyautogui` and `Pillow` in `kestrion.tools.os_toolkit` (`kestrion[os]`).
15. ~~**Real-Time Streaming Server**~~ **(BUILT)**
   - ~~Stream agent events to external UIs without polling.~~ Implemented via `kestrion serve <agent.py>` WebSocket server that broadcasts every engine event in real-time.
16. ~~**Multi-Verse Execution**~~ **(BUILT)**
   - ~~Tree-of-Thought at the infrastructure level.~~ Implemented via `MultiverseAgent`, `UniverseConfig`, and pluggable judge strategies (`LLMJudge`, `FirstCompletedJudge`, `LowestCostJudge`). Each universe is a real, durable, independently-resumable run built on `Engine.fork()`.

---

## Next Candidate Features — Month 4+

The 25-feature baseline is solid. These are the 6 highest-leverage next items:

1. **Autonomous Tool-Smithing** — When the agent encounters a task requiring a missing tool, dispatch a Tool-Smith sub-agent to synthesize Python code, validate it in `CodeSandboxToolkit`, and dynamically register it in `ToolRegistry`.
2. **Budget Guardrails (Cost Circuit Breaker)** — Hard/soft token and USD caps per run. Soft cap injects a graceful warning into the agent's context; hard cap emits `BUDGET_EXHAUSTED` and terminates cleanly.
3. ~~**Shadow Mode Replay Evals**~~ **(BUILT)** — ~~Replay historical SQLite runs from `seq=0` against updated models or prompt changes with automated LLM-as-a-judge comparison diffs and regression scorecards.~~ Shipped as `kestrion replay` (golden replay: zero live model calls, deterministic drift detection, CI-gateable exit codes) and `kestrion eval` (shadow re-run against a new model + optional LLM judge scorecard) via `kestrion.replay`. Tests: `tests/unit/test_replay.py`.
4. **Chronos Visual Scrubber** — Interactive time-travel debugging slider in `kestrion dashboard`. Scrub through any run's event sequence and fork a new universe from any step with a single click.
5. ~~**Event Subscriptions & Webhooks**~~ **(BUILT)** — ~~A pub/sub mechanism to hook into engine events (`on("waiting_on_human") -> send_slack_message()`).~~ Now `Engine.subscribe()` / `Agent.on()` + `kestrion.webhooks.WebhookForwarder`.
6. **Migrate to MCP SDK 2.x** — the 2.x SDK renames `FastMCP` → `MCPServer` (`mcp.server.mcpserver`), `streamablehttp_client` → `streamable_http_client`, and `Tool.inputSchema` → `input_schema`. Until this lands, the `mcp` extra is pinned to `mcp>=1.5.0,<2` (see CHANGELOG 0.8.1). Port with compat shims so both SDK lines keep working, mirroring the optional-import fallback pattern already used in `cli/dashboard.py`.