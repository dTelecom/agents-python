"""Streaming OpenAI-compatible chat completions and OpenRouter routing options."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from contextlib import aclosing

from ..types import LLMChatOptions, LLMChunk, Message, ToolCallResult


class _SegmentReader:
    def __init__(self):
        self.buf = ""
        self.in_array = False

    def push(self, text: str) -> list[LLMChunk]:
        self.buf += text
        if not self.in_array:
            match = re.search(r'"segments"\s*:\s*\[', self.buf)
            if not match:
                return []
            self.buf = self.buf[match.end() :]
            self.in_array = True
        segments = []
        while self.buf:
            self.buf = self.buf.lstrip(" \t\n\r,")
            if not self.buf or self.buf.startswith("]"):
                break
            try:
                item, idx = json.JSONDecoder().raw_decode(self.buf)
            except json.JSONDecodeError:
                break
            self.buf = self.buf[idx:]
            if (
                isinstance(item, dict)
                and isinstance(item.get("text"), str)
                and item.get("lang")
            ):
                segments.append(LLMChunk("segment", item["text"], item["lang"]))
        return segments


class OpenAILLM:
    endpoint = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        max_tokens: int = 512,
        temperature: float | None = 0.7,
        response_format: dict | None = None,
        client=None,
        endpoint: str | None = None,
    ):
        if not api_key or not model:
            raise ValueError("Supply an API key and model")
        import httpx

        self.api_key, self.model = api_key, model
        self.temperature, self.max_tokens = temperature, max_tokens
        self.response_format = response_format
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10))
        self._owned = client is None
        self.endpoint = endpoint or self.endpoint

    def _body(self, messages: list[Message], options: LLMChatOptions) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": options.max_tokens or self.max_tokens,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if options.tools:
            body["tools"] = list(options.tools)
            if options.tool_choice:
                body["tool_choice"] = options.tool_choice
        if self.response_format and not options.plain_text:
            body["response_format"] = self.response_format
        return body

    async def chat(
        self, messages: list[Message], options: LLMChatOptions = LLMChatOptions()
    ) -> AsyncIterator[LLMChunk]:
        request = self._body(messages, options)
        segments = _SegmentReader() if "response_format" in request else None
        calls: dict[int, dict[str, str]] = {}
        usage = None
        completed = False
        async with self.client.stream(
            "POST",
            self.endpoint,
            json=request,
            headers={"Authorization": "Bearer " + self.api_key},
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    completed = True
                    break
                packet = json.loads(payload)
                if packet.get("error"):
                    raise RuntimeError("Chat provider returned a streaming error")
                if packet.get("usage"):
                    usage = packet["usage"]
                for choice in packet.get("choices", []):
                    if choice.get("index", 0) != 0:
                        continue
                    if choice.get("finish_reason"):
                        completed = True
                    delta = choice.get("delta") or {}
                    if content := delta.get("content"):
                        if segments:
                            for chunk in segments.push(content):
                                yield chunk
                        else:
                            yield LLMChunk("token", content)
                    for part in delta.get("tool_calls", []):
                        call = calls.setdefault(
                            part["index"], {"id": "", "name": "", "arguments": ""}
                        )
                        call["id"] += part.get("id") or ""
                        for key in ("name", "arguments"):
                            call[key] += (part.get("function") or {}).get(key) or ""
        if not completed:
            raise ConnectionError("Chat stream ended before completion")
        for idx in sorted(calls):
            yield LLMChunk("tool_call", tool_call=ToolCallResult(**calls[idx]))
        yield LLMChunk("done", usage=usage)

    async def warmup(self, instructions: str):
        async with aclosing(
            self.chat(
                [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": "Hi"},
                ],
                LLMChatOptions(plain_text=True, max_tokens=1),
            )
        ) as stream:
            async for _ in stream:
                pass

    async def close(self):
        if self._owned:
            await self.client.aclose()


class OpenRouterLLM(OpenAILLM):
    endpoint = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        reasoning_effort=None,
        provider_routing=None,
        **kwargs,
    ):
        super().__init__(api_key, model, **kwargs)
        self.reasoning_effort, self.provider_routing = (
            reasoning_effort,
            provider_routing,
        )

    def _body(self, messages, options):
        body = super()._body(messages, options)
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.provider_routing:
            body["provider"] = dict(self.provider_routing)
        if "response_format" in body:
            body.setdefault("provider", {})["require_parameters"] = True
        return body
