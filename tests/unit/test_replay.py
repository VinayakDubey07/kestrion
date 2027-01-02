"""
Replay-based evals: golden replay (RecordedLLMProvider), deterministic
trajectory diffing, approval replay, LLM-as-judge, and the CLI commands.

The golden-replay identity tests are the load-bearing ones: with every
LLM call served from the event log, a re-run must reproduce the recorded
trajectory BYTE-FOR-BYTE — status, tool calls, tool results, final
output. Drift tests then prove the diff catches exactly the kinds of
change that matter (tool behavior, missing approvals) without a live
model anywhere in the suite.
"""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from kestrion.agent.agent import Agent
from kestrion.agent.decorators import tool
from kestrion.llm.base import LLMResponse, ToolCallRequest
from kestrion.replay import (
    EvalScorecard,
    LLMJudge,
    RecordedLLMProvider,
    ReplayExhaustedError,
    build_provider,
    extract_initial_messages,
    golden_replay,
    run_eval,
    seed_approvals_from_events,
)
from kestrion.replay.evals import _extract_json_object
from kestrion.store.sqlite_store import SQLiteCheckpointStore


# ---------------------------------------------------------------------------
# Fake providers — the "recorded" runs are made with these; no real model
# is contacted anywhere in this file, including during replays.
# ---------------------------------------------------------------------------

class FakeProviderCallsToolThenFinishes:
    """Turn 1: call get_cluster_state. Turn 2: final answer."""

    def __init__(self):
        self.call_count = 0

    async def complete(self, messages, tools, system=None):
        self.call_count += 1
        if self.call_count == 1:
            return LLMResponse(
                text=None,
                tool_calls=[
                    ToolCallRequest(id="call_1", name="get_cluster_state", arguments={})
                ],
                tokens_in=50, tokens_out=20, cost_usd=0.001,
                stop_reason="tool_use",
            )
        return LLMResponse(
            text="checkout-api has 2 replicas.",
            tool_calls=[],
            tokens_in=80, tokens_out=15, cost_usd=0.002,
            stop_reason="end_turn",
        )


class FakeProviderGatedThenFinishes:
    """Turn 1: call the gated apply_manifest. After the tool result is in
    history: final answer."""

    async def complete(self, messages, tools, system=None):
        if messages and messages[-1].role == "tool":
            return LLMResponse(
                text="Applied the manifest successfully.",
                tool_calls=[],
                tokens_in=70, tokens_out=12, cost_usd=0.002,
                stop_reason="end_turn",
            )
        return LLMResponse(
            text=None,
            tool_calls=[
                ToolCallRequest(
                    id="call_1", name="apply_manifest", arguments={"yaml": "replicas: 3"}
                )
            ],
            tokens_in=60, tokens_out=25, cost_usd=0.001,
            stop_reason="tool_use",
        )


class FakeProviderDifferentAnswer:
    """Same tool call, different final answer — the 'new model' in evals."""

    async def complete(self, messages, tools, system=None):
        if messages and messages[-1].role == "tool":
            return LLMResponse(
                text="The checkout-api deployment now runs 3 replicas.",
                tool_calls=[],
                tokens_in=90, tokens_out=30, cost_usd=0.003,
                stop_reason="end_turn",
            )
        return LLMResponse(
            text=None,
            tool_calls=[
                ToolCallRequest(id="call_1", name="get_cluster_state", arguments={})
            ],
            tokens_in=55, tokens_out=18, cost_usd=0.001,
            stop_reason="tool_use",
        )


class FakeJudgeProvider:
    """Returns whatever text it was constructed with — the judge's reply."""

    def __init__(self, text):
        self._text = text

    async def complete(self, messages, tools, system=None):
        return LLMResponse(text=self._text, tool_calls=[], stop_reason="end_turn")


# ---------------------------------------------------------------------------
# Tools exercised through the real @tool decorator
# ---------------------------------------------------------------------------

@tool
def get_cluster_state() -> dict:
    """Read current deployment replica counts."""
    return {"deployment": "checkout-api", "replicas": 2}


@tool(requires_approval=True)
def apply_manifest(yaml: str) -> dict:
    """kubectl apply a manifest against the cluster."""
    return {"applied": True, "yaml": yaml}


def _store_url(tmp_store) -> str:
    return f"sqlite:///{tmp_store.path}"


async def _recorded_tool_run(tmp_store):
    """A completed original run: one tool call, one final answer."""
    agent = Agent(
        provider=FakeProviderCallsToolThenFinishes(),
        tools=[get_cluster_state],
        store=_store_url(tmp_store),
    )
    result = await agent.run("How many replicas does checkout-api have?")
    assert result.status.value == "completed"
    return agent, result


# ---------------------------------------------------------------------------
# RecordedLLMProvider unit tests
# ---------------------------------------------------------------------------

async def test_recorded_provider_serves_responses_in_order():
    first = LLMResponse(text="one", tool_calls=[], tokens_in=10, tokens_out=5)
    second = LLMResponse(text="two", tool_calls=[], tokens_in=40, tokens_out=6)
    provider = RecordedLLMProvider([first, second])

    served1 = await provider.complete(messages=[], tools=[])
    served2 = await provider.complete(messages=[], tools=[])

    assert served1.text == "one" and served2.text == "two"
    assert provider.calls_served == 2
    assert provider.exhausted is True


async def test_recorded_provider_raises_on_exhaustion():
    provider = RecordedLLMProvider([LLMResponse(text="only", tool_calls=[])])
    await provider.complete(messages=[], tools=[])

    try:
        await provider.complete(messages=[], tools=[])
        raise AssertionError("expected ReplayExhaustedError")
    except ReplayExhaustedError as exc:
        assert exc.served == 1
        assert exc.recorded == 1


async def test_recorded_provider_from_run_reads_full_log(tmp_store):
    _, result = await _recorded_tool_run(tmp_store)

    provider = await RecordedLLMProvider.from_run(tmp_store, result.run_id)

    assert provider.calls_recorded == 2
    first = await provider.complete(messages=[], tools=[])
    assert first.tool_calls[0].name == "get_cluster_state"
    assert first.tokens_in == 50 and first.cost_usd == 0.001
    second = await provider.complete(messages=[], tools=[])
    assert second.text == "checkout-api has 2 replicas."


# ---------------------------------------------------------------------------
# Golden replay: identity is the pass condition
# ---------------------------------------------------------------------------

async def test_golden_replay_reproduces_the_recording_identically(tmp_store):
    _, original = await _recorded_tool_run(tmp_store)

    fresh_agent = Agent(
        provider=FakeProviderCallsToolThenFinishes(),  # never actually called
        tools=[get_cluster_state],
        store=_store_url(tmp_store),
    )
    diff = await golden_replay(fresh_agent, tmp_store, original.run_id)

    assert diff.identical is True
    assert diff.status_match and diff.tool_calls_match and diff.tool_results_match
    assert diff.final_output_match is True
    assert diff.replayed_final_output == "checkout-api has 2 replicas."
    assert len(diff.replayed_tool_calls) == 1
    assert diff.replayed_tool_calls[0].tool == "get_cluster_state"
    assert diff.replayed_tool_calls[0].args == {}
    assert diff.replayed_tool_calls[0].output == str({"deployment": "checkout-api", "replicas": 2})
    # Accounting is the RECORDED accounting, not zeros.
    assert diff.replayed_tokens == diff.original_tokens
    assert diff.replayed_llm_calls == 2 == diff.original_llm_calls


async def test_golden_replay_detects_tool_behavior_drift(tmp_store):
    _, original = await _recorded_tool_run(tmp_store)

    # Same name (so the recorded tool call still resolves), changed body:
    # the honest form of "the tool quietly changed since the recording".
    @tool
    def get_cluster_state() -> dict:
        """Read current deployment replica counts."""
        return {"deployment": "checkout-api", "replicas": 7}

    fresh_agent = Agent(
        provider=FakeProviderCallsToolThenFinishes(),
        tools=[get_cluster_state],
        store=_store_url(tmp_store),
    )
    diff = await golden_replay(fresh_agent, tmp_store, original.run_id)

    # Names and args still match (recorded responses replay verbatim), but
    # the tool RESULT changed — the drift the diff must catch.
    assert diff.tool_calls_match is True
    assert diff.tool_results_match is False
    assert diff.identical is False


async def test_golden_replay_across_approval_gate_completes_without_pausing(tmp_store):
    agent = Agent(
        provider=FakeProviderGatedThenFinishes(),
        tools=[apply_manifest],
        store=_store_url(tmp_store),
    )
    paused = await agent.run("Scale checkout-api to 3 replicas")
    assert paused.status.value == "waiting_on_human"
    final = await agent.approve(paused.run_id)
    assert final.status.value == "completed"

    fresh_agent = Agent(
        provider=FakeProviderGatedThenFinishes(),
        tools=[apply_manifest],
        store=_store_url(tmp_store),
    )
    diff = await golden_replay(fresh_agent, tmp_store, paused.run_id)

    # The human's approval was replayed: the gate never paused the re-run.
    assert diff.replayed_status == "completed"
    assert diff.identical is True


async def test_golden_replay_without_approval_seeding_pauses_at_the_gate(tmp_store):
    agent = Agent(
        provider=FakeProviderGatedThenFinishes(),
        tools=[apply_manifest],
        store=_store_url(tmp_store),
    )
    paused = await agent.run("Scale checkout-api to 3 replicas")
    await agent.approve(paused.run_id)

    fresh_agent = Agent(
        provider=FakeProviderGatedThenFinishes(),
        tools=[apply_manifest],
        store=_store_url(tmp_store),
    )
    diff = await golden_replay(fresh_agent, tmp_store, paused.run_id, replay_approvals=False)

    # Honest semantics: without seeding, the replay pauses where the
    # original eventually completed — a divergence, not a silent pass.
    assert diff.replayed_status == "waiting_on_human"
    assert diff.status_match is False
    assert diff.identical is False


async def test_golden_replay_mirrors_human_input_gates(tmp_store):
    from kestrion.agent.tools import ask_human

    class FakeProviderAsksThenFinishes:
        async def complete(self, messages, tools, system=None):
            if messages and messages[-1].role == "tool":
                return LLMResponse(
                    text="Deploying to us-east-1.",
                    tool_calls=[],
                    tokens_in=70, tokens_out=12, cost_usd=0.002,
                    stop_reason="end_turn",
                )
            return LLMResponse(
                text=None,
                tool_calls=[
                    ToolCallRequest(
                        id="call_1", name="ask_human",
                        arguments={"question": "Which region should I deploy to?"},
                    )
                ],
                tokens_in=60, tokens_out=25, cost_usd=0.001,
                stop_reason="tool_use",
            )

    agent = Agent(
        provider=FakeProviderAsksThenFinishes(),
        tools=[ask_human],
        store=_store_url(tmp_store),
    )
    paused = await agent.run("Deploy the service")
    assert paused.status.value == "waiting_on_human"
    final = await agent.provide_input(paused.run_id, "us-east-1")
    assert final.status.value == "completed"

    fresh_agent = Agent(
        provider=FakeProviderAsksThenFinishes(),
        tools=[ask_human],
        store=_store_url(tmp_store),
    )
    diff = await golden_replay(fresh_agent, tmp_store, paused.run_id)

    # The recorded answer was re-applied at the same gate; no new human
    # was consulted, and the replay completed identically.
    assert diff.replayed_status == "completed"
    assert diff.identical is True


async def test_seed_approvals_from_events_mirrors_recorded_grants(tmp_store):
    agent = Agent(
        provider=FakeProviderGatedThenFinishes(),
        tools=[apply_manifest],
        store=_store_url(tmp_store),
    )
    paused = await agent.run("Scale checkout-api to 3 replicas")
    await agent.approve(paused.run_id, role="engineer")

    events = await tmp_store.events_since(paused.run_id, 0)

    assert seed_approvals_from_events(events) == {"apply_manifest": ["engineer"]}


async def test_extract_initial_messages_returns_prefix_before_first_assistant(tmp_store):
    _, original = await _recorded_tool_run(tmp_store)

    checkpoint = await tmp_store.latest(original.run_id)
    prefix = extract_initial_messages(checkpoint)

    assert len(prefix) == 1
    assert prefix[0]["role"] == "user"
    assert "replicas" in str(prefix[0]["content"])


async def test_golden_replay_supports_explicit_prompt_override(tmp_store):
    _, original = await _recorded_tool_run(tmp_store)

    fresh_agent = Agent(
        provider=FakeProviderCallsToolThenFinishes(),
        tools=[get_cluster_state],
        store=_store_url(tmp_store),
    )
    diff = await golden_replay(
        fresh_agent,
        tmp_store,
        original.run_id,
        prompt_messages=[{"role": "user", "content": "a different prompt"}],
    )

    # The recorded responses still replay; only the initial text differs.
    assert diff.tool_results_match is True
    assert diff.final_output_match is True


# ---------------------------------------------------------------------------
# LLMJudge
# ---------------------------------------------------------------------------

async def test_llm_judge_parses_strict_json_verdict(tmp_store):
    _, original = await _recorded_tool_run(tmp_store)
    fresh_agent = Agent(
        provider=FakeProviderCallsToolThenFinishes(),
        tools=[get_cluster_state],
        store=_store_url(tmp_store),
    )
    diff = await golden_replay(fresh_agent, tmp_store, original.run_id)

    judge_text = json.dumps(
        {
            "verdict": "equivalent",
            "trajectory_fidelity": 1.0,
            "output_quality": 0.95,
            "rationale": "Trajectories are identical.",
        }
    )
    verdict = await LLMJudge(FakeJudgeProvider(judge_text)).judge(diff)

    assert verdict.verdict == "equivalent"
    assert verdict.trajectory_fidelity == 1.0
    assert verdict.output_quality == 0.95
    assert "identical" in verdict.rationale


async def test_llm_judge_degrades_to_inconclusive_on_unparseable_output(tmp_store):
    _, original = await _recorded_tool_run(tmp_store)
    fresh_agent = Agent(
        provider=FakeProviderCallsToolThenFinishes(),
        tools=[get_cluster_state],
        store=_store_url(tmp_store),
    )
    diff = await golden_replay(fresh_agent, tmp_store, original.run_id)

    verdict = await LLMJudge(FakeJudgeProvider("I think this is fine!")).judge(diff)

    assert verdict.verdict == "inconclusive"
    assert verdict.trajectory_fidelity is None
    assert "not parseable" in verdict.rationale


def test_extract_json_object_finds_json_in_prose():
    assert _extract_json_object('Sure! {"verdict": "regression"} hope that helps') == {
        "verdict": "regression"
    }
    assert _extract_json_object(None) is None
    assert _extract_json_object("no json here") is None
    assert _extract_json_object('{"broken": ') is None


# ---------------------------------------------------------------------------
# Shadow eval (run_eval) with a "new model" and a judge
# ---------------------------------------------------------------------------

async def test_run_eval_produces_judged_scorecard(tmp_store):
    _, original = await _recorded_tool_run(tmp_store)

    eval_agent = Agent(
        provider=FakeProviderDifferentAnswer(),
        tools=[get_cluster_state],
        store=_store_url(tmp_store),
    )
    judge_text = json.dumps(
        {
            "verdict": "equivalent",
            "trajectory_fidelity": 1.0,
            "output_quality": 0.9,
            "rationale": "Same tool call; the new answer is an equivalent phrasing.",
        }
    )
    scorecard = await run_eval(
        eval_agent,
        tmp_store,
        original.run_id,
        provider=FakeProviderDifferentAnswer(),
        judge_provider=FakeJudgeProvider(judge_text),
    )

    assert isinstance(scorecard, EvalScorecard)
    assert scorecard.judged is True
    assert scorecard.verdict.verdict == "equivalent"
    # Deterministic layer, honestly separated: same tool calls, different text.
    assert scorecard.diff.tool_calls_match is True
    assert scorecard.diff.final_output_match is False
    assert "Kestrion Replay Eval" in scorecard.render_markdown()
    assert scorecard.to_dict()["verdict"] == "equivalent"


async def test_run_eval_without_judge_reports_diff_only(tmp_store):
    _, original = await _recorded_tool_run(tmp_store)

    eval_agent = Agent(
        provider=FakeProviderCallsToolThenFinishes(),
        tools=[get_cluster_state],
        store=_store_url(tmp_store),
    )
    scorecard = await run_eval(
        eval_agent,
        tmp_store,
        original.run_id,
        provider=FakeProviderCallsToolThenFinishes(),
    )

    assert scorecard.judged is False
    assert scorecard.verdict is None
    assert scorecard.diff.identical is True


# ---------------------------------------------------------------------------
# build_provider specs
# ---------------------------------------------------------------------------

def test_build_provider_parses_ollama_openai_anthropic_specs(monkeypatch):
    # The OpenAI/Anthropic SDK clients refuse construction without
    # credentials; replay CLI users will have real env keys set.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    from kestrion.llm.ollama_provider import OllamaProvider

    provider = build_provider("ollama:qwen3.5:9b")
    assert isinstance(provider, OllamaProvider)
    assert provider.model == "qwen3.5:9b"  # model names containing ':' survive

    from kestrion.llm.openai_provider import OpenAIProvider

    assert isinstance(build_provider("openai:gpt-4o-mini"), OpenAIProvider)

    from kestrion.llm.anthropic_provider import AnthropicProvider

    assert isinstance(build_provider("anthropic:claude-sonnet-4-6"), AnthropicProvider)


def test_build_provider_rejects_malformed_and_unknown_specs():
    for bad in ("no-colon", "bogus:model", ":model", "ollama:"):
        try:
            build_provider(bad)
            raise AssertionError(f"expected ValueError for {bad!r}")
        except ValueError:
            pass


# ---------------------------------------------------------------------------
# CLI end-to-end (subprocess, same pattern as test_cli.py)
# ---------------------------------------------------------------------------

AGENT_FILE = '''
from kestrion.agent.agent import Agent
from kestrion.agent.decorators import tool


class FakeProvider:
    def __init__(self):
        self.call_count = 0

    async def complete(self, messages, tools, system=None):
        self.call_count += 1
        if self.call_count == 1:
            from kestrion.llm.base import LLMResponse, ToolCallRequest
            return LLMResponse(
                text=None,
                tool_calls=[ToolCallRequest(id="call_1", name="get_cluster_state", arguments={})],
                tokens_in=50, tokens_out=20, cost_usd=0.001,
                stop_reason="tool_use",
            )
        from kestrion.llm.base import LLMResponse
        return LLMResponse(text="checkout-api has 2 replicas.", tool_calls=[],
                           tokens_in=80, tokens_out=15, cost_usd=0.002,
                           stop_reason="end_turn")


@tool
def get_cluster_state() -> dict:
    """Read current deployment replica counts."""
    return {"deployment": "checkout-api", "replicas": 2}


agent = Agent(
    provider=FakeProvider(),
    tools=[get_cluster_state],
    store="sqlite:///replay_cli_test.db",
)
'''


def _run_cli(*args, cwd):
    env_path = str(Path(__file__).parent.parent.parent / "src")
    import os

    env = {**os.environ, "PYTHONPATH": env_path}
    return subprocess.run(
        [sys.executable, "-m", "kestrion.cli.main", *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
    )


def test_cli_replay_passes_on_identical_golden_replay(tmp_path):

    db_path = str(tmp_path / "replay_cli_test.db")

    async def record():
        store = SQLiteCheckpointStore(path=db_path)
        agent = Agent(
            provider=FakeProviderCallsToolThenFinishes(),
            tools=[get_cluster_state],
            store=store,
        )
        return await agent.run("How many replicas does checkout-api have?")

    original = asyncio.run(record())
    agent_file = tmp_path / "agent.py"
    agent_file.write_text(AGENT_FILE)

    result = _run_cli(
        "replay", original.run_id, "--file", str(agent_file), "--store", db_path, cwd=str(tmp_path)
    )

    assert result.returncode == 0, result.stderr
    assert "PASS" in result.stdout
    assert "identical" in result.stdout


def test_cli_replay_fails_with_exit_1_on_tool_drift(tmp_path):

    db_path = str(tmp_path / "replay_cli_test.db")

    async def record():
        store = SQLiteCheckpointStore(path=db_path)
        agent = Agent(
            provider=FakeProviderCallsToolThenFinishes(),
            tools=[get_cluster_state],
            store=store,
        )
        return await agent.run("How many replicas does checkout-api have?")

    original = asyncio.run(record())

    drifted = AGENT_FILE.replace('"replicas": 2}', '"replicas": 7}')
    agent_file = tmp_path / "agent.py"
    agent_file.write_text(drifted)

    result = _run_cli(
        "replay", original.run_id, "--file", str(agent_file), "--store", db_path, cwd=str(tmp_path)
    )

    assert result.returncode == 1, result.stderr
    assert "FAIL" in result.stdout
    assert "diverged" in result.stdout


def test_cli_replay_json_output_matches_diff_shape(tmp_path):
    db_path = str(tmp_path / "replay_cli_test.db")

    async def record():
        store = SQLiteCheckpointStore(path=db_path)
        agent = Agent(
            provider=FakeProviderCallsToolThenFinishes(),
            tools=[get_cluster_state],
            store=store,
        )
        return await agent.run("How many replicas does checkout-api have?")

    original = asyncio.run(record())
    agent_file = tmp_path / "agent.py"
    agent_file.write_text(AGENT_FILE)

    result = _run_cli(
        "replay", original.run_id, "--file", str(agent_file),
        "--store", db_path, "--json", cwd=str(tmp_path),
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["identical"] is True
    assert payload["status_match"] is True
    assert payload["replayed_final_output"] == "checkout-api has 2 replicas."


def test_cli_eval_rejects_bad_model_spec(tmp_path):
    agent_file = tmp_path / "agent.py"
    agent_file.write_text(AGENT_FILE)

    result = _run_cli(
        "eval", "run_missing",
        "--file", str(agent_file),
        "--model", "bogus",
        "--store", str(tmp_path / "nonexistent.db"),
        cwd=str(tmp_path),
    )

    assert result.returncode in (2, 3), result.stderr


def test_cli_replay_errors_on_missing_run(tmp_path):
    agent_file = tmp_path / "agent.py"
    agent_file.write_text(AGENT_FILE)
    db_path = str(tmp_path / "replay_cli_test.db")
    SQLiteCheckpointStore(path=db_path)  # empty db, no runs

    result = _run_cli(
        "replay", "run_never_existed", "--file", str(agent_file), "--store", db_path, cwd=str(tmp_path)
    )

    assert result.returncode == 2, result.stderr
