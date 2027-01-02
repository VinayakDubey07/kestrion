"""
Tests for OpenAIProvider's response parsing, especially the malformed
tool-call-arguments recovery path. No real OpenAI server or API key
needed — these fake the SDK response shape directly, mirroring the
Ollama provider's offline tests.
"""

from types import SimpleNamespace

import openai

from kestrion.llm.openai_provider import OpenAIProvider


def _tool_call(id: str, name: str, arguments: str):
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(id=id, function=function)


def _fake_completion(content=None, tool_calls=None, prompt_tokens=30, completion_tokens=10):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(choices=[choice], usage=usage)


def _patch_client(monkeypatch, completion):
    class _FakeCompletions:
        async def create(self, **kwargs):
            return completion

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = _FakeChat()

    monkeypatch.setattr(openai, "AsyncOpenAI", _FakeAsyncOpenAI)


async def test_openai_provider_parses_well_formed_tool_call(monkeypatch):
    _patch_client(monkeypatch, _fake_completion(tool_calls=[
        _tool_call("call_1", "get_weather", '{"city": "Bangalore"}'),
    ]))

    provider = OpenAIProvider(model="gpt-4o")
    response = await provider.complete(messages=[], tools=[])

    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].id == "call_1"
    assert response.tool_calls[0].name == "get_weather"
    assert response.tool_calls[0].arguments == {"city": "Bangalore"}
    assert response.tokens_in == 30
    assert response.tokens_out == 10
    assert response.stop_reason == "tool_calls"


async def test_openai_provider_recovers_from_malformed_tool_call_json(monkeypatch):
    """
    Regression test: truncated JSON in tool_call arguments (e.g. cut off
    by max_tokens) must not crash the whole provider call — it should
    surface as an empty-arguments tool call with a visible note, so the
    agent loop can continue (and the LLM can see the failure and retry)
    instead of an unhandled exception taking down the run. Mirrors the
    same guarantee the Ollama provider's tests make.
    """
    _patch_client(monkeypatch, _fake_completion(
        content="Let me check that for you.",
        tool_calls=[_tool_call("call_1", "get_weather", '{"city": "Bangalore"')],  # missing closing brace
    ))

    provider = OpenAIProvider(model="gpt-4o")
    response = await provider.complete(messages=[], tools=[])  # must not raise

    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "get_weather"
    assert response.tool_calls[0].arguments == {}  # malformed args -> empty, not a crash
    assert "malformed tool-call" in response.text
    assert "get_weather" in response.text


async def test_openai_provider_recovers_from_empty_arguments_string(monkeypatch):
    """
    GPT models sometimes emit `arguments: ""` for no-arg tools. The bare
    json.loads treated that as a crash; it must now parse to empty args.
    """
    _patch_client(monkeypatch, _fake_completion(tool_calls=[
        _tool_call("call_1", "list_files", ""),
    ]))

    provider = OpenAIProvider(model="gpt-4o")
    response = await provider.complete(messages=[], tools=[])  # must not raise

    assert response.tool_calls[0].name == "list_files"
    assert response.tool_calls[0].arguments == {}
    assert "list_files" in response.text


async def test_openai_provider_handles_no_tool_calls(monkeypatch):
    _patch_client(monkeypatch, _fake_completion(content="It's sunny today."))

    provider = OpenAIProvider(model="gpt-4o")
    response = await provider.complete(messages=[], tools=[])

    assert response.tool_calls == []
    assert response.text == "It's sunny today."
    assert response.stop_reason == "stop"
