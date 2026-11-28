"""Streaming conversation orchestration adapted from agents-js v0.12.0."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import aclosing
from time import monotonic
from typing import Any

from .conversation import BargeIn, ContextManager, SentenceSplitter
from .types import (
    AgentState,
    AgentTool,
    AudioSink,
    LLMChatOptions,
    LLMPlugin,
    RespondMode,
    SpeechEvent,
    STTPartialEnd,
    STTPlugin,
    STTReady,
    STTStream,
    Tool,
    ToolCallResult,
    ToolContext,
    TTSPlugin,
    TurnMetrics,
)

log = logging.getLogger(__name__)


def timestamp() -> float:
    return monotonic() * 1000


class Events:
    def __init__(self) -> None:
        self._callbacks: dict[str, list[Callable]] = defaultdict(list)

    def on(self, event: str, callback: Callable) -> Callable:
        self._callbacks[event].append(callback)
        return callback

    def off(self, event: str, callback: Callable) -> None:
        self._callbacks[event].remove(callback)

    async def emit(self, event: str, *args: Any) -> None:
        if event == "error" and not self._callbacks[event]:
            log.error("Agent error: %s", type(args[0]).__name__)
        for listener in tuple(self._callbacks[event]):
            result = listener(*args)
            if inspect.isawaitable(result):
                await result


class Pipeline(Events):
    def __init__(
        self,
        *,
        stt: STTPlugin,
        llm: LLMPlugin,
        instructions: str,
        audio_output: AudioSink,
        tts: TTSPlugin | None = None,
        respond_mode: RespondMode = "always",
        agent_name: str = "assistant",
        name_variants: Sequence[str] = (),
        before_respond: Callable | None = None,
        tools: Sequence[Tool] = (),
        max_context_tokens: int = 5000,
        memory=None,
    ):
        super().__init__()
        if respond_mode not in ("always", "addressed"):
            raise ValueError("respond_mode must be always or addressed")
        self.stt, self.llm, self.tts = stt, llm, tts
        self.output = audio_output
        self.context = ContextManager(instructions, max_context_tokens)
        self.respond_mode = respond_mode
        self.names = tuple(
            name.casefold() for name in (agent_name, *name_variants) if name
        )
        self.before_respond = before_respond
        self.memory = memory
        self.definitions = tuple(
            t.definition if isinstance(t, AgentTool) else t for t in tools
        )
        self.handlers = {
            t.definition["function"]["name"]: t
            for t in tools
            if isinstance(t, AgentTool)
        }
        self.state: AgentState = "idle"
        self.running = True
        self.streams: dict[str, STTStream] = {}
        self._listeners: dict[str, asyncio.Task] = {}
        self._lock = asyncio.Lock()
        self._work: asyncio.Task | None = None
        self._summary: asyncio.Task | None = None
        self._warmup: dict[str, asyncio.Task] = {}
        self._revision = 0
        self._played = False
        self._language: str | None = None
        self._force_whisper = False
        self.barge_in = BargeIn()

    @property
    def processing(self) -> bool:
        return bool(self._work and not self._work.done())

    def warmup(self) -> None:
        """Begin provider warmup after an issued room session has been linked."""
        if not self.running:
            return

        async def prepare(fn, args):
            try:
                await fn(*args)
            except Exception as exc:
                log.debug("Provider warmup failed (%s)", type(exc).__name__)

        for key, provider, args in (
            ("llm", self.llm, (self.context.instructions,)),
            ("tts", self.tts, ()),
        ):
            fn = getattr(provider, "warmup", None)
            if fn and key not in self._warmup:
                self._warmup[key] = asyncio.create_task(prepare(fn, args))

    async def _state(self, state: AgentState) -> None:
        if self.state != state:
            self.state = state
            await self.emit("agent_state", state)

    async def add_participant(self, identity: str) -> STTStream:
        async with self._lock:
            if not self.running:
                raise RuntimeError("Pipeline has stopped")
            if identity in self.streams:
                return self.streams[identity]
            stream = await self.stt.create_stream(language=self._language)
            if (
                self._language
                and self._force_whisper
                and (change := getattr(stream, "set_language", None))
            ):
                await change(self._language, force_whisper=True)
            self.streams[identity] = stream
            self._listeners[identity] = asyncio.create_task(
                self._listen(identity, stream)
            )
            return stream

    async def _listen(self, identity: str, stream: STTStream) -> None:
        try:
            async for event in stream:
                await self.transcribe(identity, event)
        except Exception as exc:
            await self.emit("error", exc)

    async def remove_participant(self, identity: str) -> None:
        async with self._lock:
            stream = self.streams.pop(identity, None)
            listener = self._listeners.pop(identity, None)
            if listener:
                listener.cancel()
                await asyncio.gather(listener, return_exceptions=True)
            if stream:
                await stream.close()

    async def set_stt_language(
        self, language: str, *, force_whisper: bool = False
    ) -> None:
        self._language, self._force_whisper = language, force_whisper
        for stream in tuple(self.streams.values()):
            if change := getattr(stream, "set_language", None):
                await change(language, force_whisper=force_whisper)

    async def transcribe(self, speaker: str, event: SpeechEvent) -> None:
        if not self.running:
            return
        if isinstance(event, STTReady):
            await self.emit("stt_ready", speaker, event)
            return
        if isinstance(event, STTPartialEnd):
            await self.emit("partial_end", speaker, event)
            return
        if event.provisional:
            await self.emit("transcription_partial", speaker, event)
        await self.emit("transcription", speaker, event)
        if not event.is_final:
            if event.text.strip() and self._played:
                await self.interrupt()
            await self._state("listening")
            return
        if not (text := event.text.strip()):
            return
        received = timestamp()
        if self.memory:
            await self.memory.store_turn(speaker, text, False)
        if self.respond_mode == "addressed":
            if not any(name in text.casefold() for name in self.names):
                return
            if self.before_respond:
                allow = self.before_respond(speaker, text)
                if inspect.isawaitable(allow):
                    allow = await allow
                if not allow:
                    return
        self._revision += 1
        revision = self._revision
        await self.interrupt()
        if self.running and revision == self._revision:
            self._launch(
                lambda: self._respond(
                    speaker, text, event.stt_duration or 0.0, received
                )
            )

    def _launch(self, coro) -> asyncio.Task:
        self._played = False
        self._work = asyncio.create_task(self._cycle(coro))
        self.barge_in.start_cycle(self._work)
        return self._work

    async def _cycle(self, coro) -> None:
        try:
            await coro()
        except Exception as exc:
            self.output.clear()
            await self.emit("error", exc)
        finally:
            self._played = False
            await self._state("idle")

    async def interrupt(self) -> None:
        task = self._work
        if task and not task.done() and task is not asyncio.current_task():
            audible = self._played
            first = self.barge_in.trigger()
            if first:
                self.output.clear()
                if audible:
                    await self.emit("interrupted")
            await asyncio.gather(task, return_exceptions=True)

    async def wait_until_idle(self) -> None:
        while self._work:
            task = self._work
            await asyncio.gather(task, return_exceptions=True)
            if self._work is task:
                break

    async def _play(
        self,
        text: str,
        language: str | None,
        *,
        ssml: str | None = None,
        on_audio: Callable[[], None] | None = None,
    ) -> None:
        if self.tts:
            if ssml is not None:
                stream = self.tts.synthesize_ssml(ssml)
            else:
                stream = self.tts.synthesize(text, language=language)
            async with aclosing(stream):
                async for pcm in stream:
                    if pcm:
                        await self.output.write(pcm)
                        if on_audio:
                            on_audio()
                        self._played = True
                        await self._state("speaking")
        clean = getattr(self.tts, "clean_text", lambda value: value)
        await self.emit("sentence", clean(text))

    async def _run_tool(self, call: ToolCallResult, tool: AgentTool) -> str:
        try:
            args = json.loads(call.arguments)
            if not isinstance(args, dict):
                raise ValueError("Expected a JSON object")
            async with asyncio.timeout(tool.timeout):
                value = tool.handler(args, ToolContext(call))
                if inspect.isawaitable(value):
                    value = await value
            return (
                value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False)
            )
        except TimeoutError:
            return json.dumps({"error": "Tool timed out"})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    async def _respond(self, speaker, text, stt_ms, received):
        started = timestamp()
        for warmup in self._warmup.values():
            await asyncio.shield(warmup)
        self.context.add_user_turn(speaker, text)
        memory = await self.memory.search_relevant(text) if self.memory else ""
        await self._state("thinking")
        llm_started = timestamp()
        first_token = first_sentence = first_audio = None
        tool_ms = 0.0
        tool_count = 0
        sentences: asyncio.Queue = asyncio.Queue(maxsize=8)
        spoken: list[str] = []

        async def queue(value, lang=None):
            nonlocal first_sentence
            if value:
                if first_sentence is None:
                    first_sentence = timestamp()
                await sentences.put((value, lang))

        async def produce():
            nonlocal first_token, tool_count, tool_ms
            for round_number in range(4):
                splitter = SentenceSplitter()
                calls: list[ToolCallResult] = []
                round_text: list[str] = []
                options = LLMChatOptions(
                    tools=self.definitions,
                    tool_choice="none" if round_number == 3 else None,
                )

                async def generate():
                    # JS retries only an empty successful result. Never replay streamed work or a provider error.
                    for _ in range(3):
                        produced = False
                        async with aclosing(
                            self.llm.chat(self.context.build_messages(memory), options)
                        ) as response:
                            async for item in response:
                                if (
                                    item.type in ("token", "segment")
                                    and item.text
                                    or item.tool_call
                                ):
                                    produced = True
                                yield item
                        if produced:
                            return

                async with aclosing(generate()) as stream:
                    async for chunk in stream:
                        if chunk.type in ("token", "segment") and chunk.text:
                            if first_token is None:
                                first_token = timestamp()
                            if chunk.type == "segment" and round_text:
                                round_text.append(" ")
                            round_text.append(chunk.text)
                            if chunk.type == "segment":
                                await queue(splitter.flush())
                                await queue(chunk.text, chunk.language)
                            else:
                                for sentence in splitter.push(chunk.text):
                                    await queue(sentence)
                        elif chunk.type == "tool_call" and chunk.tool_call:
                            calls.append(chunk.tool_call)
                await queue(splitter.flush())
                if not calls:
                    if round_text:
                        self.context.add_agent_turn("".join(round_text))
                    break
                for call in calls:
                    await self.emit("tool_call", call)
                tool_count += len(calls)
                if round_number == 3 or any(c.name not in self.handlers for c in calls):
                    break
                before = timestamp()
                results = [
                    (call, await self._run_tool(call, self.handlers[call.name]))
                    for call in calls
                ]
                tool_ms += timestamp() - before
                self.context.add_tool_exchange("".join(round_text), results)
            await sentences.put(None)

        def record_audio():
            nonlocal first_audio
            if first_audio is None:
                first_audio = timestamp()

        async def consume():
            while (segment := await sentences.get()) is not None:
                sentence, language = segment
                await self._play(sentence, language, on_audio=record_audio)
                spoken.append(sentence)

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(produce())
            tasks.create_task(consume())
        await self.output.drain()
        answer = " ".join(spoken)
        if answer:
            if self.memory:
                await self.memory.store_turn("assistant", answer, True)
            await self.emit("response", answer)
        elapsed = lambda end, begin: (
            end - begin if end is not None and begin is not None else None
        )
        await self.emit(
            "metrics",
            TurnMetrics(
                speaker,
                stt_ms,
                started - received,
                llm_started - started,
                elapsed(first_token, llm_started),
                elapsed(first_sentence, llm_started),
                elapsed(first_audio, first_sentence),
                stt_ms + first_audio - received if first_audio is not None else None,
                tool_ms,
                tool_count,
            ),
        )
        self._schedule_summary()

    def _schedule_summary(self) -> None:
        if self.context.should_summarize and (
            self._summary is None or self._summary.done()
        ):

            async def summarize():
                try:
                    await self.context.summarize(self.llm)
                except Exception as exc:
                    await self.emit("error", exc)

            self._summary = asyncio.create_task(summarize())

    async def say(self, text: str, *, ssml: str | None = None) -> None:
        if not self.running or self.processing:
            return
        if ssml is not None and not hasattr(self.tts, "synthesize_ssml"):
            raise ValueError("TTS provider does not support complete-document SSML")

        async def play():
            if warmup := self._warmup.get("tts"):
                await asyncio.shield(warmup)
            await self._state("thinking")
            await self._play(text, None, ssml=ssml)
            await self.output.drain()
            self.context.add_agent_turn(text)
            if self.memory:
                await self.memory.store_turn("assistant", text, True)
            await self.emit("response", text)
            self._schedule_summary()

        task = self._launch(play)
        await asyncio.gather(task, return_exceptions=True)

    async def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        self._revision += 1
        task = self._work
        if task and not task.done():
            task.cancel()
            self.output.clear()
            await asyncio.gather(task, return_exceptions=True)
        for warmup in self._warmup.values():
            warmup.cancel()
        await asyncio.gather(*self._warmup.values(), return_exceptions=True)
        if self._summary:
            self._summary.cancel()
            await asyncio.gather(self._summary, return_exceptions=True)
        await asyncio.gather(
            *(self.remove_participant(key) for key in tuple(self.streams))
        )
        await self._state("idle")
