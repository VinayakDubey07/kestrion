"""
OpenAI provider. Requires the `openai` package — install via
`pip install kestrion[openai]`.

Also usable for ANY OpenAI-compatible API (many hosted providers mimic
this wire format) by passing a custom base_url.
"""

from __future__ import annotations

import json
from typing import Any

from kestrion.core.types import ToolSpec
from kestrion.llm.base import LLMResponse, Message, ToolCallRequest, TextBlock, ImageBlock

try:
    import openai
except ImportError as exc:
    raise ImportError(
        "The openai package is required to use OpenAIProvider. "
        "Install it with: pip install kestrion[openai]"
    ) from exc


_PRICING_PER_MTOK = {
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.6),
    "gpt-4.1": (2.0, 8.0),
}


def _estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    price_in, price_out = _PRICING_PER_MTOK.get(model, (0.0, 0.0))
    return (tokens_in / 1_000_000) * price_in + (tokens_out / 1_000_000) * price_out


class OpenAIProvider:
    """Implements the LLMProvider protocol structurally."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 4096,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self._client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url)

    def _to_openai_messages(self, messages: list[Message], system: str | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system:
            out.append({"role": "system", "content": system})
        for m in messages:
            if m.role == "system" and system:
                continue
            if m.role == "tool":
                content_str = m.content if isinstance(m.content, str) else str(m.content or "")
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": content_str})
            elif m.role == "assistant" and m.tool_calls:
                content = ""
                if isinstance(m.content, str):
                    content = m.content
                elif isinstance(m.content, list):
                    content = "".join(b.text for b in m.content if isinstance(b, TextBlock))
                out.append({
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in m.tool_calls
                    ],
                })
            else:
                if isinstance(m.content, list):
                    blocks: list[dict[str, Any]] = []
                    for b in m.content:
                        if isinstance(b, TextBlock):
                            blocks.append({"type": "text", "text": b.text})
                        elif isinstance(b, ImageBlock):
                            blocks.append({
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{b.media_type};base64,{b.data}"
                                }
                            })
                    out.append({"role": m.role, "content": blocks}) # type: ignore[dict-item]
                else:
                    out.append({"role": m.role, "content": m.content or ""})
        return out

    def _to_openai_tools(self, tools: list[ToolSpec]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
            }
            for t in tools
        ]

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system: str | None = None,
        output_schema: Any = None,
    ) -> LLMResponse:
        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._to_openai_messages(messages, system),
        }
        if tools:
            kwargs["tools"] = self._to_openai_tools(tools)
        if output_schema is not None:
            from kestrion.llm.structured import resolve_output_schema
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": resolve_output_schema(output_schema),
                },
            }

        response = await self._client.chat.completions.create(**kwargs)  # type: ignore[call-overload]
        choice = response.choices[0]

        tool_calls = []
        malformed_calls: list[str] = []
        if choice.message.tool_calls:
            for i, tc in enumerate(choice.message.tool_calls):
                # Models occasionally emit malformed or truncated JSON
                # arguments (cut off mid-object by max_tokens, or an empty
                # string for no-arg tools). Surfacing this as a synthetic
                # tool call with an error lets the agent loop recover (the
                # LLM sees the failure and can retry) instead of crashing
                # the whole run with an unhandled exception — the same
                # recovery pattern OllamaProvider already uses.
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    malformed_calls.append(tc.function.name or f"call_{i}")
                    args = {}
                tool_calls.append(
                    ToolCallRequest(
                        id=tc.id or f"openai_call_{i}",
                        name=tc.function.name,
                        arguments=args,
                    )
                )

        text = choice.message.content
        if malformed_calls:
            note = (
                f"[kestrion: malformed tool-call arguments from model for: "
                f"{', '.join(malformed_calls)} — treated as empty arguments]"
            )
            text = f"{text}\n{note}" if text else note

        tokens_in = response.usage.prompt_tokens if response.usage else 0
        tokens_out = response.usage.completion_tokens if response.usage else 0

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=_estimate_cost(self.model, tokens_in, tokens_out),
            stop_reason=choice.finish_reason,
        )