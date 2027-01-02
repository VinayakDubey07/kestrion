<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/images/logo-dark.svg" />
    <img src=".github/images/logo.svg" width="420" alt="Kestrion — a durable-execution-first framework for production AI agents" />
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/kestrion/"><img src="https://img.shields.io/pypi/v/kestrion.svg?color=blue" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/kestrion/"><img src="https://img.shields.io/pypi/dm/kestrion.svg" alt="PyPI downloads" /></a>
  <a href="https://pypi.org/project/kestrion/"><img src="https://img.shields.io/pypi/pyversions/kestrion.svg" alt="Python versions" /></a>
  <a href="https://github.com/VinayakDubey07/kestrion/actions/workflows/ci.yml"><img src="https://github.com/VinayakDubey07/kestrion/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License" /></a>
</p>

# Kestrion

**Production AI agents that pause for humans and survive crashes — because state is an event log, not a variable.**

[v0.8.1 on PyPI](https://pypi.org/project/kestrion/) · 25 agentic features, every one tested · Apache 2.0

Most agent frameworks are strong at *authoring* an agent loop. Kestrion is built around a narrower, tougher bet:
**state is never mutated directly — it's derived by folding an immutable log of events.** Crash recovery,
approval gates, and observability follow from that one decision, rather than being bolted on later.

## The demo that matters: pause on approval

<p align="center">
  <img src=".github/images/demo-pause-resume.gif" width="720" alt="A real Kestrion run: the agent reads cluster state, hits the scale_service approval gate and pauses as waiting_on_human; the process is hard-killed with SIGKILL; kestrion trace shows the event log survived the crash; a brand-new process approves and resumes the run to completion" />
  <br />
  <sub>A real run: the agent reads cluster state, hits the <code>scale_service</code> approval gate and pauses.
  The process is <strong>hard-killed</strong> mid-run — then a <strong>brand-new process</strong> approves and
  resumes it from the same store file. Local <code>qwen3.5</code> via Ollama; no API key.
  Scripts: <a href="examples/readme_demo">examples/readme_demo</a>.</sub>
</p>

A mutating action marked `requires_approval=True` cannot execute until a human says so — the *run itself*
pauses, enforced centrally by the engine, not by code discipline in every tool.

```python
import asyncio
from kestrion.agent.agent import Agent
from kestrion.agent.decorators import tool
from kestrion.llm.anthropic_provider import AnthropicProvider

@tool
def get_cluster_state() -> dict:
    """Read current deployment replica counts."""
    return {"deployment": "checkout-api", "replicas": 2}

@tool(requires_approval=True)
def apply_manifest(yaml: str) -> dict:
    """kubectl apply a manifest against the cluster."""
    return {"applied": True}

async def main():
    agent = Agent(
        provider=AnthropicProvider(model="claude-sonnet-4-6"),
        tools=[get_cluster_state, apply_manifest],
        store="sqlite:///agent_runs.db",
    )
    result = await agent.run("Check checkout-api and scale it up by one if it's under 3 replicas")
    print(result.status)   # "waiting_on_human" — paused BEFORE the mutating call
    print(result.output)

asyncio.run(main())
```

And the part that makes it *durable*: resuming works from a completely independent process — a brand-new
process sharing only the store file. Approving is a one-liner:

```python
# Anywhere else, any time later:
result = await agent.approve(run_id)
print(result.status)  # "completed"
```

That guarantee is the same one that makes crash recovery free: any process holding the event log can
reconstruct a run's exact state and continue it.

## Install

```bash
pip install kestrion            # zero required dependencies
```

Every integration is an optional extra — an Ollama-only user never installs the `anthropic` or `openai` packages:

<table>
<tr>
<td width="33%" valign="top"><b>LLM providers</b><br />
<sub>Ollama is live-verified end to end; Anthropic and OpenAI are implemented against documented API shapes (see Known gaps).</sub><br />
<code>pip install kestrion[ollama]</code><br />
<code>pip install kestrion[anthropic]</code><br />
<code>pip install kestrion[openai]</code>
</td>
<td width="33%" valign="top"><b>Integrations</b><br />
<sub>MCP client & server, browser automation, RAG, computer-use.</sub><br />
<code>pip install kestrion[mcp]</code><br />
<code>pip install kestrion[browser]</code><br />
<code>pip install kestrion[chroma]</code>
</td>
<td width="33%" valign="top"><b>Everything</b><br />
<sub>All providers, MCP, Postgres store, OTel, Playwright, ChromaDB, desktop automation.</sub><br />
<code>pip install kestrion[all]</code><br />
<sub>Postgres only:</sub> <code>kestrion[postgres]</code>
</td>
</tr>
</table>

## Why Kestrion

- **Crash recovery is the default.** Any process — the original one or a brand new one — can reconstruct a
  run's exact state from the store and continue it.
- **Human-approval gates pause the run itself**, not just a function call. A tool marked as requiring
  approval can't be invoked without it, enforced centrally by `Engine.call_tool`.
- **Observability comes from the same log everything else does** — token counts, cost, and full trace
  history, not a separate system bolted on after.

## Architecture

```mermaid
flowchart TD
    %% Define Styles
    classDef user fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#312e81
    classDef agent fill:#f0fdf4,stroke:#22c55e,stroke-width:2px,color:#14532d
    classDef engine fill:#fffbeb,stroke:#f59e0b,stroke-width:2px,color:#78350f
    classDef store fill:#f8fafc,stroke:#cbd5e1,stroke-width:2px,color:#334155
    classDef llm fill:#fdf4ff,stroke:#d946ef,stroke-width:2px,color:#701a75
    classDef tools fill:#ecfdf5,stroke:#10b981,stroke-width:2px,color:#064e3b

    %% Actors & High Level
    User(("🧑‍💻 User / App")):::user
    Agent["🤖 Agent (kestrion.agent.Agent)"]:::agent

    User -- "run('Fix the bug...')" --> Agent

    %% Core Engine Flow
    subgraph Core ["Core Execution Engine"]
        Engine["⚙️ Engine (State Machine)"]:::engine
        State["📦 AgentState (scratch dict)"]:::engine

        Node_Entry("Node: __entry__"):::engine
        Node_LLM("Node: __llm__"):::engine
        Node_Tools("Node: __tools__"):::engine

        Engine --> State
        Engine -. "Routes" .-> Node_Entry
        Node_Entry --> Node_LLM
        Node_LLM -- "Requires Tool" --> Node_Tools
        Node_Tools -- "Tool Output" --> Node_LLM
        Node_LLM -- "Final Answer" --> Finish(("End")):::engine
    end

    Agent -- "Drives" --> Engine

    %% Storage Layer
    subgraph Storage ["Persistence (SQLite)"]
        Store[("💽 SQLiteCheckpointStore")]:::store
        Checkpoints[/"Table: checkpoints"\]:::store
        Events[/"Table: events"\]:::store

        Store --> Checkpoints
        Store --> Events
    end

    Engine -- "Log Event / Save Checkpoint" --> Store
    Store -- "Fork / Resume / Time-Travel" --> Engine

    %% LLM Providers
    subgraph Models ["LLM Provider Abstraction"]
        Provider["🔌 LLMProvider Interface"]:::llm
        Anthropic["AnthropicProvider"]:::llm
        OpenAI["OpenAIProvider (Gemini, etc)"]:::llm
        Ollama["OllamaProvider"]:::llm

        Provider -.-> Anthropic
        Provider -.-> OpenAI
        Provider -.-> Ollama
    end

    Node_LLM -- "complete()" --> Provider

    %% Tools
    subgraph Toolkit ["Tool Execution"]
        LocalTools["Local Functions (@tool)"]:::tools
        Approval["Human-in-the-Loop Gates"]:::tools
        Sandbox["CodeSandboxToolkit"]:::tools
    end

    Node_Tools -- "Executes" --> LocalTools
    Node_Tools -- "Wait for Approval" --> Approval
    LocalTools -.-> Sandbox
```

## What you can build

<table>
<tr>
<td width="33%" valign="top"><b>Approval-gated ops agents</b><br /><sub>Safe read tools auto-run; anything mutating waits for a human. Infrastructure agents, ops bots, anything touching a database or cluster.</sub></td>
<td width="33%" valign="top"><b>Multi-step sign-off workflows</b><br /><sub>Approval chains across roles ("engineer" AND "manager"), optionally with a deadline after which the request expires.</sub></td>
<td width="33%" valign="top"><b>Agents that survive restarts</b><br /><sub>Deploy, crash the process, resume from a different one. <code>agent.resume(run_id)</code> works from a totally different process than the one that started the run.</sub></td>
</tr>
<tr>
<td valign="top"><b>Delegating agent teams</b><br /><sub>Sub-agents via <code>Agent.as_tool()</code> (approval propagates to the parent) and full conversation handoff via <code>Agent.as_handoff_target()</code>.</sub></td>
<td valign="top"><b>MCP-connected agents</b><br /><sub>Consume tools from real MCP servers, or expose a whole agent as an MCP server for Claude Code — with approval gating intact both ways.</sub></td>
<td valign="top"><b>DAG-orchestrated pipelines</b><br /><sub><code>kestrion.scheduler.Pipeline</code>: concurrent researchers, a synthesizer waiting on both, token-bucket rate limits, every run in the shared store.</sub></td>
</tr>
</table>

## Features at a glance

| | Feature | How |
|--|---------|-----|
| 🛡️ | **Approval gates** — the run itself pauses | `@tool(requires_approval=True)` |
| 👥 | **Multi-role approval chains** | `@tool(requires_approval=["engineer", "manager"])` |
| ⏱️ | **Time-boxed approvals** — expire, don't hang | `@tool(approval_timeout_seconds=3600)` |
| ⏯️ | **Crash recovery** — resume from any process | `agent.resume(run_id)` |
| 🕰️ | **Time-travel debugging** | `kestrion fork <run_id> --at-seq <seq>` |
| 👤 | **Human-in-the-loop input** | `ask_human` tool + `agent.provide_input()` |
| 🤖 | **Sub-agents & handoff** | `Agent.as_tool()` / `Agent.as_handoff_target()` |
| 🔌 | **MCP, both directions** | `MCPClient.stdio()` / `serve_agent()` |
| 🖼️ | **Vision / multi-modal** | `TextBlock` / `ImageBlock` |
| ✅ | **Structured outputs (JSON mode)** | `Agent(output_schema=Employee)` |
| 🧱 | **Pydantic tool schemas** | `BaseModel` directly in `@tool` signatures |
| 🧪 | **Secure code sandbox** | `CodeSandboxToolkit` |
| 📚 | **RAG / vector search** | `RAGToolkit` + `VectorStore` |
| 🔀 | **Multi-verse execution** | `MultiverseAgent` |
| 🔔 | **Event subscriptions & webhooks** | `agent.on(...)` / `WebhookForwarder` |
| 🔁 | **Golden replay & replay evals** | `kestrion replay` / `kestrion eval` |
| 📡 | **Real-time streaming** | `stream_to_vercel` / `kestrion serve` |
| 📊 | **Live trace-DAG dashboard** | `kestrion dashboard` |

<details>
<summary><strong>Full feature table — 30 capabilities, each with its proof</strong></summary>

| Feature | Status | Proof |
|---------|--------|-------|
| Event Sourcing & Crash Recovery | Proven | Built-in, tested across all agent runs |
| Approval Gates (RBAC, Timeouts) | Proven | Live-verified with MCP client/server |
| Horizontal Scale (Multi-worker) | Proven | `postgres_store.py` + DAG Scheduler |
| Security (Secret injection) | Proven | `SecretProvider` protocol |
| Vision / Multi-modal Support | Proven | Native `TextBlock` / `ImageBlock` |
| OpenTelemetry & GenAI Semantics | Proven | `OpenTelemetryProvider` (OTel GenAI conventions) |
| Structured JSON Logging | Proven | `kestrion.observability` (NDJSON for Datadog/Splunk) |
| Swarm Routing (Supervision) | Proven | `SupervisorNode` |
| Dynamic Tool Discovery | Proven | `ToolRegistry` and `find_and_load_tool` |
| Interactive Visual Builder | Proven | `kestrion dashboard` -> `/playground` |
| Live WebSocket Trace DAG | Proven | `kestrion dashboard` (real-time SVG/DOM DAG) |
| Pydantic Tool Schemas | Proven | Native `BaseModel` parameters in `@tool` |
| Browser Automation Agent | Proven | `BrowserToolkit` with Playwright (`kestrion[browser]`) |
| Generative UI Streaming | Proven | `kestrion.adapters.vercel.stream_to_vercel` |
| Secure Code Sandbox | Proven | `CodeSandboxToolkit` |
| Structured Outputs (JSON Mode)| Proven | `Agent(output_schema=...)` |
| RAG / Vector Search | Proven | `RAGToolkit` & `VectorStore` |
| Data Loss Prevention (PII) | Proven | `PIIRedactionMiddleware` |
| Cross-Run Episodic Memory | Proven | `MemoryToolkit` (SQLite FTS5) |
| Computer-Use Automation | Proven | `OSToolkit` (`kestrion[os]`) |
| Real-Time Streaming Server | Proven | `kestrion serve` (WebSockets) |
| Multi-Verse Execution | Proven | `MultiverseAgent` (parallel universe branching) |
| Sub-Agents & Multi-Agent Handoff | Proven | `Agent.as_tool()` / `Agent.as_handoff_target()` |
| Memory / Context Compaction | Proven | `SummarizationNode` + `CONTEXT_COMPACTED` events |
| Parallel Tool Calls (batch-safe) | Proven | All-or-nothing gating in `Engine.call_tool` |
| Human-in-the-Loop Input | Proven | `ask_human` tool + `Agent.provide_input()` |
| Multi-Role Approval Chains & Deadlines | Proven | `@tool(requires_approval=[...], approval_timeout_seconds=...)` |
| DAG Multi-Agent Scheduler | Proven | `kestrion.scheduler.Pipeline` + token-bucket `RateLimiter` |
| Time-Travel Debugging | Proven | `kestrion fork <run_id> --at-seq <seq>` |
| Event Subscriptions & Webhooks | Proven | `Engine.subscribe()` / `Agent.on()` + `WebhookForwarder` |
| Golden Replay (zero-model CI regression) | Proven | `kestrion replay <run_id> --file agent.py` — exit 1 on drift |
| Shadow-Mode Replay Evals (LLM judge) | Proven | `kestrion eval <run_id> --model ... --judge ...` |

</details>

## Usage guide

<details>
<summary><strong>Multi-step approval chains</strong></summary>

A tool can require approval from more than one role, not just a single yes/no:

```python
@tool(requires_approval=["engineer", "manager"])
def deploy_to_prod() -> dict:
    """Deploys to production. Needs both an engineer and a manager to sign off."""
    ...
```

The run stays paused until every required role has approved — recorded via
`Engine.record_approval(state, "deploy_to_prod", role="engineer")`, which adds a role without
clobbering any already recorded (writing to `scratch` directly can silently destroy a
partially-satisfied chain — use `record_approval`, not a manual dict assignment).

</details>

<details>
<summary><strong>Time-boxed approvals</strong></summary>

A gated tool can carry a deadline. If nobody approves in time, the run transitions to a new terminal
status, `EXPIRED`, instead of waiting forever:

```python
@tool(requires_approval=True, approval_timeout_seconds=3600.0)
def restart_service() -> dict:
    """Restarts a service. Must be approved within an hour."""
    ...

result = await agent.resume(run_id)            # default: status -> EXPIRED if the deadline passed
result = await agent.resume(run_id, on_expired="raise")  # or raise RunExpiredError instead
```

</details>

<details>
<summary><strong>Human-in-the-loop input (ask for input)</strong></summary>

While approval gates pause the engine for a binary yes/no, sometimes the agent needs a specific piece of
information from a human (an API key, a 2FA code, a clarification). Use the built-in `ask_human` tool —
the engine suspends execution exactly like an approval, then resumes with the answer:

```python
from kestrion.agent.tools import ask_human

# The agent invokes ask_human and the run halts.
# Your app asks the human, then:
await agent.provide_input(run_id, text="My favorite color is Blue.", tool="ask_human")
```

</details>

<details>
<summary><strong>Vision & multi-modal inputs</strong></summary>

Images are native, strictly-typed content blocks mapped automatically to each provider's wire format:

```python
import base64
from kestrion.llm.base import TextBlock, ImageBlock

with open("receipt.jpg", "rb") as f:
    base64_img = base64.b64encode(f.read()).decode("utf-8")

result = await agent.run([
    TextBlock(text="Extract the total amount from this receipt and format it as JSON."),
    ImageBlock(data=base64_img, media_type="image/jpeg")
])
```

</details>

<details>
<summary><strong>Parallel tool calls — batch-safe</strong></summary>

If a model requests multiple tool calls in one turn, Kestrion runs them concurrently — with a safety
guarantee: a batch either fully executes or cleanly pauses with nothing partially run. If any call in the
batch is gated and unapproved, **none** of the calls in that batch run, not even the safe ones sitting
alongside it.

</details>

<details>
<summary><strong>Sub-agents, delegation, and handoff</strong></summary>

Any `Agent` can be wrapped as a tool another agent calls — delegation with zero new engine machinery:

```python
specialist = Agent(provider=..., tools=[...], store=shared_store_url)
planner = Agent(
    provider=...,
    tools=[specialist.as_tool("check_inventory", "Ask the inventory specialist")],
    store=shared_store_url,  # SAME store — required for the sub-agent's run to be independently resumable
)
```

If the sub-agent's run pauses for approval, the **parent** run pauses too — the parent's
`scratch["_pending_approval"]["missing_roles"]` will contain `"sub_agent:<run_id>"`, naming exactly
which nested run needs resuming first.

Handoff is the other direction and fully transfers the conversation:
`Agent.as_handoff_target()` hands the entire conversation to another agent, which takes over
completely (the original agent does not resume control).

</details>

<details>
<summary><strong>MCP client — consume external tools</strong></summary>

Connect to a real MCP server and use its tools exactly like `@tool` functions, including approval
gating. MCP itself has no approval concept — `requires_approval` here is how you opt specific MCP
tools into Kestrion's gating, by name:

```python
from kestrion.mcp.client import MCPClient

async with MCPClient.stdio(command="python3", args=["my_mcp_server.py"]) as client:
    tools = await client.list_tools(requires_approval=["apply_manifest"])
    agent = Agent(provider=..., tools=tools, store="sqlite:///agent_runs.db")
```

</details>

<details>
<summary><strong>MCP server — expose an agent (safely)</strong></summary>

Expose a Kestrion `Agent` as a real MCP server so something like Claude Code can connect and call its
full reasoning loop as a single tool:

```python
from kestrion.mcp.server import serve_agent

agent = Agent(provider=..., tools=[...], store="sqlite:///agent.db")
mcp_server = serve_agent(agent, name="ops-agent", description="Ask the ops agent a question")
mcp_server.run(transport="stdio")
```

This deliberately exposes ONE MCP tool — `ask_agent(prompt)` — rather than the agent's individual raw
tools. Exposing raw tools would let a caller invoke them directly, bypassing `Engine.call_tool`'s approval
gating entirely. The full reasoning loop, including all approval gates, runs on every `ask_agent` call,
and a paused run is surfaced as a clear message (not an MCP error).

</details>

<details>
<summary><strong>Pipeline / multi-agent orchestration</strong></summary>

Run a team of agents as a **DAG** — some concurrently, others waiting on upstream results:

```python
from kestrion.scheduler import Pipeline, AgentTask, RateLimiterConfig

pipeline = Pipeline(
    tasks=[
        AgentTask("researcher_a", agent=agent_a, prompt="Research Python's history and use cases"),
        AgentTask("researcher_b", agent=agent_b, prompt="Research Rust's history and use cases"),
        AgentTask(
            "synthesizer",
            agent=synth_agent,
            prompt="Compare the two languages",
            depends_on=["researcher_a", "researcher_b"],   # waits for both
        ),
    ],
    max_workers=3,
    rate_limiter_config=RateLimiterConfig(requests_per_minute=60),  # None for Ollama
)

results = await pipeline.run()
```

`researcher_a` and `researcher_b` run concurrently in the worker pool; `synthesizer` starts only when
both finish (dependency resolution uses `asyncio.Event` per task, no polling). If one task fails,
independent branches keep running (`fail_fast=False` default); dependents are marked `SKIPPED` with a
clear reason. Every run lands in the shared store and is visible in `kestrion dashboard`.

</details>

<details>
<summary><strong>First-class Pydantic tool schemas</strong></summary>

Tools accept strongly-typed Pydantic `BaseModel` instances directly. Kestrion extracts the nested JSON
schema (field descriptions, `ge`/`le` constraints) and parses incoming arguments into validated models:

```python
from pydantic import BaseModel, Field
from kestrion.agent.decorators import tool

class ClusterScaleRequest(BaseModel):
    service_name: str = Field(description="Name of the deployment/service to scale")
    target_replicas: int = Field(ge=1, le=20, description="Target number of pods (1-20)")
    canary: bool = Field(default=False, description="Whether to scale as canary rollout")

@tool(requires_approval=True)
def scale_service(request: ClusterScaleRequest) -> dict:
    """Scale a microservice deployment with strict validation rules."""
    return {"status": "scaled", "service": request.service_name, "replicas": request.target_replicas}
```

If an LLM produces arguments failing validation (e.g. `target_replicas=50`), `@tool` returns a clean
`ToolResult.error` with the validation message back to the LLM so it can correct its call automatically.

</details>

<details>
<summary><strong>Structured outputs (JSON mode)</strong></summary>

Return guaranteed, schema-validated Python objects instead of raw text, with cross-provider JSON schema
injection:

```python
from pydantic import BaseModel, Field

class Employee(BaseModel):
    name: str = Field(description="Full employee name")
    role: str = Field(description="Job title")

agent = Agent(provider=..., output_schema=Employee)
result = await agent.run("Find prime numbers up to 10")
```

</details>

<details>
<summary><strong>Secure code sandbox</strong></summary>

Run dynamically generated Python in a strictly isolated environment:

```python
from kestrion.tools import CodeSandboxToolkit

sandbox = CodeSandboxToolkit(workspace_dir="./tmp", mode="subprocess")
agent = Agent(
    provider=...,
    tools=sandbox.get_tools()  # run_python_code, write_file, read_file, list_files
)
```

The sandbox strictly blocks path traversal (e.g. `../../etc/passwd`), sanitizes environment variables to
hide API keys, and cleans up temporary files on `sandbox.close()`.

</details>

<details>
<summary><strong>RAG / vector search</strong></summary>

Equip agents with native vector search via a flexible `VectorStore` protocol (zero-setup in-memory store
or ChromaDB):

```python
from kestrion.agent import Agent
from kestrion.tools import RAGToolkit
from kestrion.rag import ChromaVectorStore

store = ChromaVectorStore(persist_directory="./knowledge_base")
toolkit = RAGToolkit(store)

with open("company_policies.md") as f:
    toolkit.ingest_text(f.read(), "policies", chunk_size=1000)

agent = Agent(provider=..., tools=toolkit.get_tools())
```

</details>

<details>
<summary><strong>Calling REST or SOAP APIs from a tool</strong></summary>

`@tool` wraps any Python function — there's no special Kestrion API for HTTP:

```python
import httpx
from kestrion.agent.decorators import tool

@tool
def get_order_status(order_id: str) -> dict:
    """Fetch order status from the orders API."""
    response = httpx.get(f"https://api.example.com/orders/{order_id}", timeout=10.0)
    response.raise_for_status()
    return response.json()
```

Any exception — timeout, 4xx/5xx, connection error — becomes a clean `ToolResult.error` rather than
crashing the run. What's **not** automatic: timeouts, retries, and secrets handling are on you to write
explicitly. See [`examples/rest_api_tool`](examples/rest_api_tool) for the patterns that matter in
practice. SOAP follows the identical shape with `zeep` instead of `httpx`.

</details>

## CLI quick reference

| Category | Commands |
|----------|----------|
| **Project** | `kestrion init ./my-agent` |
| **Run & chat** | `kestrion run agent.py` · `kestrion chat agent.py` |
| **Traces** | `kestrion trace run_id --store db` · `--mermaid` for a flowchart |
| **Time travel** | `kestrion fork run_id --at-seq 5` |
| **Replay & evals** | `kestrion replay run_id --file agent.py` (golden: zero model calls, CI-gateable) · `kestrion eval run_id --file agent.py --model ollama:qwen3.5:9b --judge ollama:qwen3.5:9b` |
| **Dashboard** | `kestrion dashboard --port 8000` (add an agent script for live chat) |
| **Streaming** | `kestrion serve agent.py` (WebSockets) |
| **Deploy** | `kestrion deploy --target k8s --name my-agent --image ...` |

`kestrion deploy` generates a complete K8s manifest (Namespace, ConfigMap, Secret stub, Deployment,
PersistentVolumeClaim, Service) and a `Dockerfile`. It never puts a real API key in the output — only a
clearly-labelled placeholder.

## Live trace-DAG dashboard

```bash
kestrion dashboard --port 8000 --store agent_runs.db
```

- **Interactive Trace DAG**: the state-machine graph (`__entry__` ➔ `__llm__` ➔ `__tools__`), sub-agent
  handoffs, approval pauses, and branching multiverse executions, rendered in real time.
- **Live WebSocket streaming**: new events appear as they're logged, no page refresh.
- **Direct inspection**: click any node or tool execution to see full input payloads, model completion
  parameters, tool arguments, and cost/token breakdowns.

## Enterprise observability & security

**OpenTelemetry GenAI conventions** — Datadog, Honeycomb, Dynatrace, or Jaeger via standard spans
(`gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.tool.name`):

```python
from kestrion.telemetry import OpenTelemetryProvider

agent = Agent(provider=provider, tools=tools, telemetry=OpenTelemetryProvider(service_name="payment-agent"))
```

**Structured NDJSON logging** — zero external dependencies, ready for CloudWatch, Datadog, Splunk, or Loki:

```python
from kestrion.observability import configure_structured_logging
configure_structured_logging(level="INFO")
```

Multiple telemetry providers compose via `CompositeTelemetryProvider` or by passing a list.

**Security posture** (deep dive in [Security Architecture](docs/security.md)):
- API keys and tokens are never stored in plain text or passed in state — injected at runtime via the
  `SecretProvider` protocol
- Every LLM request, tool execution, and state change is durably recorded in the immutable event log
- Mutating actions gated behind role-based multi-step approval chains
- `PIIRedactionMiddleware` scrubs sensitive PII before data is sent to external AI providers
- Vulnerability disclosure policy in [SECURITY.md](SECURITY.md)

## Known gaps (honest, not aspirational)

- **MCP is fully two-directional, both sides live-verified.** `kestrion.mcp.client.MCPClient`
  connects to real MCP servers (stdio or streamable-HTTP) and is tested against a real test-fixture
  server, including the full approval-gating flow. `kestrion.mcp.server.serve_agent()` exposes a
  Kestrion `Agent` as a real MCP server, also live-verified end to end — a caller like Claude Code
  can connect and invoke the agent's full reasoning loop (including approval gating) as a single
  MCP tool. See [`examples/ops_demo`](examples/ops_demo) for a worked example using both.
- **Anthropic and OpenAI providers are implemented against documented API shapes but not yet
  smoke-tested against a live API call** — no API key has been used to verify them in practice.
  **Ollama is verified live** — `tests/unit/test_smoke_ollama.py` and
  [`examples/ops_demo`](examples/ops_demo) both run real agents against a real local Ollama server
  and pass. One real, observed limitation worth knowing: small local models can produce plain-text
  output *describing* a tool call and a plausible-sounding result without ever actually emitting a
  real tool-call request — Kestrion has no way to detect this, because there's genuinely no
  `ToolCallRequest` for the engine to act on; the model just wrote a paragraph claiming success.
  This is a model-capability limitation, not something Kestrion's approval gating or event logging
  can catch, since nothing was actually called. Hosted models (Claude, GPT) are far more reliable
  about this in practice, though unverified live as of this writing (see above).
- **Multi-agent handoff is built.** `Agent.as_handoff_target()` transfers an entire conversation to
  another agent, which takes over completely (distinct from sub-agents/delegation, where the
  original agent stays in control).
- **Memory/context compaction is built.** Long-running conversations are automatically summarized
  by the agent when history thresholds (`max_history_turns` or `max_history_tokens`) are exceeded.
- **Pipeline orchestration is built.** The `kestrion.scheduler` package provides a `Pipeline` class with a DAG-based runner, bounded `WorkerPool`, and shared token-bucket `RateLimiter` with exponential backoff. See [`examples/pipeline_demo.py`](examples/pipeline_demo.py) and the Pipeline section above.

## Examples

- [`examples/pipeline_demo.py`](examples/pipeline_demo.py) — a live demo of the `Pipeline`
  scheduler: two researcher agents run concurrently, a synthesizer agent waits for both to finish,
  all results saved to a shared SQLite store and viewable in the dashboard.
- [`examples/kubectl_agent`](examples/kubectl_agent) — the original worked example, demonstrating
  pause-on-approval and resume-after-restart using the raw `Engine`/`Node` primitives directly
  (useful for understanding what `Agent` builds on top of).
- [`examples/rest_api_tool`](examples/rest_api_tool) — patterns for calling REST/SOAP APIs from a
  tool: explicit timeouts, gating a mutating call, reading secrets from the environment, and
  writing your own retry loop.
- [`examples/ops_demo`](examples/ops_demo) — an integration demo exercising parallel tool calls,
  sub-agent delegation, a multi-role approval chain with a timeout, and multi-agent handoff
  together against a real local Ollama model. Run live, this also surfaced a real limitation: a
  small local model can describe a fabricated tool call and result in plain text without ever
  emitting a real tool-call request — see the Known Gaps note above.
- [`tests/unit/test_smoke_ollama.py`](tests/unit/test_smoke_ollama.py) — a live, real smoke test
  against a local Ollama server. Skips automatically if Ollama isn't running.
- [`tests/unit/test_mcp_client.py`](tests/unit/test_mcp_client.py) — a live test against a real
  MCP server (`tests/fixtures/mock_mcp_server.py`), including the approval-gating integration.
- [`examples/mcp_server.py`](examples/mcp_server.py) — a worked example exposing a Kestrion agent
  as an MCP server over stdio.
- [`tests/unit/test_mcp_server.py`](tests/unit/test_mcp_server.py) — a live test of the MCP
  server side (`serve_agent()`), verifying a paused run is correctly surfaced through the MCP
  protocol rather than misreported as an error.
- [`tests/unit/test_cli.py`](tests/unit/test_cli.py) — CLI integration tests for `kestrion init`,
  `kestrion run`, and `kestrion deploy --target k8s`, including the security check that generated
  manifests never contain real-looking API keys.

## Documentation

- [Getting Started](docs/getting-started.md)
- [Architecture](docs/architecture.md)
- Concepts: [Event Sourcing](docs/concepts/event-sourcing.md) ·
  [Checkpointing](docs/concepts/checkpointing.md) ·
  [Approval Gates](docs/concepts/approval-gates.md) ·
  [Sub-Agents vs. Handoff](docs/concepts/sub-agents-vs-handoff.md)
- [API Reference](docs/api-reference/index.md) · [Security](docs/security.md)

## Governance & commercial support

- **Contribution model:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Vulnerability disclosure:** [SECURITY.md](SECURITY.md)
- **Public roadmap:** [GitHub Issues](https://github.com/VinayakDubey07/kestrion/issues) and [roadmap.md](roadmap.md)

Evaluating Kestrion for production? We offer design partnerships and commercial support:
**vinayak@kestrion.in**

## Development

```bash
git clone https://github.com/VinayakDubey07/kestrion.git
cd kestrion
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -v          # fast, hermetic; live tests auto-skip without Ollama/Postgres
ruff check src/ tests/
```

## Roadmap

Next up: Autonomous Tool-Smithing, Budget Guardrails (token/USD hard caps), Shadow Mode Replay Evals,
Chronos Time-Travel Visual Scrubber, and Event Subscriptions & Webhooks. All 25 agentic features are
built — see the [CHANGELOG](CHANGELOG.md) for the full history and [roadmap.md](roadmap.md) for the
detailed, dated plan.

## License

Apache 2.0 — see [LICENSE](LICENSE).
