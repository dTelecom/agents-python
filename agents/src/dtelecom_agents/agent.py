"""Standalone dTelecom room voice agent."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .types import LLMPlugin, RespondMode, STTPlugin, Tool, TTSPlugin

if TYPE_CHECKING:
    from dtelecom_rtc import Room
    from dtelecom_server import CloudClient

    from .memory import MemoryConfig, RoomMemory

from .pipeline import Events, Pipeline
from .room import AudioInput, AudioOutput, RoomConnection


class VoiceAgent(Events):
    def __init__(
        self,
        *,
        stt: STTPlugin,
        llm: LLMPlugin,
        instructions: str,
        tts: TTSPlugin | None = None,
        on_data_message: Callable[[bytes, str, str | None], None | Awaitable[None]]
        | None = None,
        memory: RoomMemory | MemoryConfig | None = None,
        respond_mode: RespondMode = "always",
        agent_name: str = "assistant",
        name_variants: Sequence[str] = (),
        before_respond: Callable[[str, str], bool | Awaitable[bool]] | None = None,
        tools: Sequence[Tool] = (),
        max_context_tokens: int = 5000,
    ):
        super().__init__()
        self.stt, self.tts, self.llm = stt, tts, llm
        self.instructions = instructions
        self.on_data_message = on_data_message
        self._memory_config = memory
        self.memory = None
        if respond_mode not in ("always", "addressed") or max_context_tokens < 1:
            raise ValueError("Invalid response mode or context budget")
        self.options = dict(
            respond_mode=respond_mode,
            agent_name=agent_name,
            name_variants=name_variants,
            before_respond=before_respond,
            tools=tools,
            max_context_tokens=max_context_tokens,
        )
        self.running = False
        self.connection = None
        self.pipeline: Pipeline | None = None
        self.audio_output = None
        self._source = None
        self._tracks: dict[str, tuple[object, asyncio.Task]] = {}
        self._track_lock = asyncio.Lock()
        self._dump_dir: Path | None = None
        self._stopping = False

    @property
    def room(self) -> Room | None:
        return self.connection.room if self.connection else None

    def enable_audio_dump(self, directory: str | Path):
        self._dump_dir = Path(directory)
        if self.audio_output:
            self.audio_output.dump_dir = self._dump_dir

    def _link_grant(self, session_id):
        for provider in (self.stt, self.tts):
            if link := getattr(provider, "set_webrtc_session_id", None):
                link(session_id)

    async def start(
        self,
        room: str,
        *,
        cloud: CloudClient | None = None,
        token: str | None = None,
        ws_url: str | None = None,
        fallback_urls: Sequence[str] = (),
        identity: str = "agent",
        name: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        ttl: str | float = "6h",
    ) -> None:
        from dtelecom_rtc import AudioSource

        if self.connection:
            raise RuntimeError("Agent is already active")
        from .memory import MemoryConfig, RoomMemory

        if isinstance(self._memory_config, MemoryConfig):
            if self._memory_config.enabled:
                self.memory = RoomMemory(
                    self._memory_config.scope or room, self._memory_config.db_path
                )
        else:
            self.memory = self._memory_config
        self.connection = RoomConnection()
        self._source = AudioSource(sample_rate=48000, channels=1)
        self.audio_output = AudioOutput(self._source)
        self.audio_output.dump_dir = self._dump_dir
        self.pipeline = Pipeline(
            stt=self.stt,
            llm=self.llm,
            instructions=self.instructions,
            tts=self.tts,
            memory=self.memory,
            audio_output=self.audio_output,
            **self.options,
        )
        for event in (
            "transcription",
            "transcription_partial",
            "partial_end",
            "stt_ready",
            "sentence",
            "response",
            "agent_state",
            "interrupted",
            "tool_call",
            "metrics",
            "error",
        ):
            self.pipeline.on(event, lambda *args, key=event: self.emit(key, *args))
        self.room.on("track_subscribed", self._subscribed)
        self.room.on("track_unsubscribed", self._unsubscribed)
        self.room.on("participant_disconnected", self._departed)
        self.room.on("reconnected", self._reconcile_recognizers)
        self.room.on("data_received", self._data)
        self.room.on("disconnected", self._disconnected)
        self.running = True
        try:
            await self.connection.connect(
                room,
                cloud=cloud,
                token=token,
                ws_url=ws_url,
                fallback_urls=fallback_urls,
                identity=identity,
                name=name,
                ttl=ttl,
                api_key=api_key,
                api_secret=api_secret,
                on_grant=self._link_grant,
                on_error=lambda exc: self.emit("error", exc),
            )
            if self.tts:
                await self.room.publish_audio("agent-voice", self._source)
            self.pipeline.warmup()
            await self.emit("connected")
        except BaseException:
            await self.stop()
            raise

    async def _subscribed(self, track, publication, participant):
        key = participant.identity
        async with self._track_lock:
            if not self.running:
                return
            if key in self._tracks:
                old_track, old_task = self._tracks[key]
                if old_track is track:
                    return
                old_task.cancel()
                await asyncio.gather(old_task, return_exceptions=True)
            try:
                stream = await self.pipeline.add_participant(key)
            except Exception as exc:
                await self.emit("error", exc)
                return

            async def forward():
                try:
                    await AudioInput.pipe(track, stream)
                except Exception as exc:
                    if self.running:
                        await self.emit("error", exc)

            self._tracks[key] = (track, asyncio.create_task(forward()))

    async def _unsubscribed(self, track, publication, participant):
        async with self._track_lock:
            entry = self._tracks.get(participant.identity)
            if entry and entry[0] is track:
                self._tracks.pop(participant.identity)
                entry[1].cancel()
                await asyncio.gather(entry[1], return_exceptions=True)

    async def _departed(self, participant):
        async with self._track_lock:
            room = self.room
            if not self.running or room is None or not room.is_connected:
                return
            # A local full rejoin clears its old roster. Keep an authenticated
            # recognizer across that change until the new roster is available.
            if room.participant_by_identity(participant.identity) is None:
                await self.pipeline.remove_participant(participant.identity)

    async def _reconcile_recognizers(self):
        async with self._track_lock:
            room = self.room
            if not self.running or room is None or not room.is_connected:
                return
            identities = {p.identity for p in room.remote_participants.values()}
            for identity in tuple(self.pipeline.streams):
                if identity not in identities:
                    await self.pipeline.remove_participant(identity)

    async def _data(self, payload, participant, kind, topic):
        if self.running and self.on_data_message:
            result = self.on_data_message(
                payload, participant.identity if participant else "", topic
            )
            if inspect.isawaitable(result):
                await result

    async def _disconnected(self, reason=None):
        if self.running and not self._stopping:
            await self.stop(reason)

    async def say(self, text):
        if self.pipeline:
            await self.pipeline.say(text)

    async def say_ssml(self, document, display_text):
        if self.pipeline:
            await self.pipeline.say(display_text, ssml=document)

    async def set_stt_language(self, language, *, force_whisper=False):
        if self.pipeline:
            await self.pipeline.set_stt_language(language, force_whisper=force_whisper)

    async def stop(self, reason=None):
        if not self.connection or self._stopping:
            return
        self._stopping, self.running = True, False
        try:
            async with self._track_lock:
                readers = [task for _, task in self._tracks.values()]
                self._tracks.clear()
                for reader in readers:
                    reader.cancel()
                await asyncio.gather(*readers, return_exceptions=True)
            if self.pipeline:
                await self.pipeline.stop()
            if close := getattr(self.tts, "close", None):
                await close()
            if self.memory:
                try:
                    await self.memory.end_session(self.llm)
                finally:
                    await self.memory.close()
        finally:
            try:
                await self.connection.close()
            finally:
                if self._source:
                    self._source.close()
                if self.audio_output:
                    self.audio_output.clear()
                self.connection = self.pipeline = self.audio_output = self._source = (
                    None
                )
                self._stopping = False
                await self.emit("disconnected", reason)
