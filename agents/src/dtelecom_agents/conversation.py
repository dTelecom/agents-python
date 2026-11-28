"""Conversation primitives adapted from dTelecom agents-js, Apache-2.0."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from contextlib import aclosing

from .types import LLMChatOptions, LLMPlugin, Message, ToolCallResult


class SentenceSplitter:
    _end = re.compile(r"""[.!?؟]+["'”’»)\]]*\s+|[。！？।]+["'”’」』)）]*\s*""")
    _short = frozenset("e.g i.e etc vs mr mrs ms dr prof st approx inc ltd u.s".split())

    def __init__(self) -> None:
        self.buffer = ""

    def push(self, token: str) -> list[str]:
        self.buffer += token
        chunks = []
        while self.buffer:
            end = self._boundary()
            if end is None:
                break
            chunks.append(self.buffer[:end].strip())
            self.buffer = self.buffer[end:]
        return chunks

    def _boundary(self) -> int | None:
        for match in self._end.finditer(self.buffer):
            if self.buffer[match.start()] == ".":
                word = re.search(r"([\w.]+)$", self.buffer[: match.start()])
                if word and word[1].lower() in self._short:
                    continue
            if len(self.buffer[: match.end()].strip()) >= 20:
                return match.end()
        if len(self.buffer) >= 250:
            clause = re.search(r"[,;:—]\s*", self.buffer)
            if clause and clause.start() >= 20:
                return clause.end()
            space = self.buffer.rfind(" ", 0, 251)
            if space >= 20:
                return space + 1
        return None

    def flush(self) -> str:
        text, self.buffer = self.buffer.strip(), ""
        return text

    def reset(self) -> None:
        self.buffer = ""


class ContextManager:
    def __init__(
        self,
        instructions: str,
        max_context_tokens: int = 5000,
        recent_turns_to_keep: int = 4,
    ):
        if max_context_tokens <= 0 or recent_turns_to_keep < 1:
            raise ValueError("Expected a positive context budget and recent turn count")
        self.instructions = instructions
        self.budget = max_context_tokens
        self.recent = recent_turns_to_keep
        self.turns: list[list[Message]] = []
        self.summary = ""
        self._generation = 0

    def add_user_turn(self, speaker: str, text: str) -> None:
        self.turns.append([{"role": "user", "content": f"[{speaker}]: {text}"}])

    def add_agent_turn(self, text: str) -> None:
        self.turns.append([{"role": "assistant", "content": text}])

    def add_tool_exchange(
        self, content: str, results: list[tuple[ToolCallResult, str]]
    ) -> None:
        group: list[Message] = [
            {
                "role": "assistant",
                "content": content or None,
                "tool_calls": [call.to_wire() for call, _ in results],
            }
        ]
        group.extend(
            {"role": "tool", "tool_call_id": call.id, "content": value}
            for call, value in results
        )
        self.turns.append(group)

    def build_messages(self, memory: str = "") -> list[Message]:
        messages = [{"role": "system", "content": self.instructions}]
        if memory:
            messages.append(
                {
                    "role": "system",
                    "content": "Relevant context from past conversations:\n" + memory,
                }
            )
        if self.summary:
            messages.append(
                {
                    "role": "system",
                    "content": "Conversation summary so far:\n" + self.summary,
                }
            )
        return messages + [m.copy() for group in self.turns for m in group]

    @property
    def should_summarize(self) -> bool:
        size = len(self.summary) + sum(
            len(json.dumps(group, ensure_ascii=False)) for group in self.turns
        )
        return len(self.turns) > self.recent and size > self.budget * 4

    async def summarize(self, llm: LLMPlugin) -> None:
        count = len(self.turns) - self.recent
        if count <= 0:
            return
        generation = self._generation
        body = json.dumps(self.turns[:count], ensure_ascii=False)
        messages = [
            {
                "role": "system",
                "content": "Summarize the conversation, preserving key facts and decisions.",
            },
            {"role": "user", "content": self.summary + "\n" + body},
        ]
        pieces = []
        async with aclosing(
            llm.chat(messages, LLMChatOptions(plain_text=True))
        ) as stream:
            async for chunk in stream:
                if chunk.type in ("token", "segment"):
                    pieces.append(chunk.text)
        if generation == self._generation and (summary := "".join(pieces).strip()):
            self.summary = summary
            del self.turns[:count]
            self._generation += 1

    def reset(self) -> None:
        self._generation += 1
        self.turns.clear()
        self.summary = ""


class TurnDetector:
    def __init__(self, on_turn_end: Callable[[], None], silence_timeout: float = 0.8):
        self.callback = on_turn_end
        self.timeout = silence_timeout
        self.timer: asyncio.TimerHandle | None = None

    def handle_transcription(self, text: str, is_final: bool) -> None:
        self.reset()
        if is_final and text.strip():
            self.timer = asyncio.get_running_loop().call_later(
                self.timeout, self.callback
            )

    def force_turn_end(self) -> None:
        self.reset()
        self.callback()

    def reset(self) -> None:
        if self.timer:
            self.timer.cancel()
            self.timer = None


class BargeIn:
    def __init__(self) -> None:
        self.interrupted = False
        self.task: asyncio.Task | None = None

    def start_cycle(self, task: asyncio.Task) -> None:
        self.interrupted = False
        self.task = task

    def trigger(self) -> bool:
        if self.interrupted or not self.task or self.task.done():
            return False
        self.interrupted = True
        self.task.cancel()
        return True

    def reset(self) -> None:
        self.task = None
        self.interrupted = False
