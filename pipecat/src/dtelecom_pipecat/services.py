"""Pipecat speech services backed by the dTelecom speech clients."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import numpy as np
from dtelecom_server.speech import SpeechCredentials, STTStream, TTSStream
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from .frames import ParticipantLeftFrame, SpeechSessionFrame


class DTelecomSTTService(STTService):
    def __init__(
        self,
        credentials: SpeechCredentials,
        *,
        language: str = "auto",
        partials: bool = True,
        smart_turn: bool = False,
        force_whisper: bool = False,
        propose_turns: bool = False,
        **kwargs,
    ):
        super().__init__(
            sample_rate=16000,
            settings=STTSettings(
                language=language, model="whisper" if force_whisper else None
            ),
            **kwargs,
        )
        self._credentials = credentials
        self._options = dict(partials=partials, smart_turn=smart_turn)
        self._propose = propose_turns
        self._streams: dict[str, STTStream] = {}
        self._readers: dict[str, asyncio.Task] = {}
        self._resamplers: dict[str, Any] = {}
        self._speaking: dict[str, str | None] = {}

    @property
    def send_sample_rate(self):
        return 16000

    async def _resample_audio_frame(self, frame: InputAudioRawFrame) -> bytes:
        user = getattr(frame, "user_id", "")
        if user not in self._resamplers:
            self._resamplers[user] = create_stream_resampler()
        pcm = frame.audio
        if frame.num_channels > 1:
            samples = np.frombuffer(pcm, dtype="<i2").reshape(-1, frame.num_channels)
            pcm = np.rint(samples.mean(axis=1)).astype("<i2").tobytes()
        return await self._resamplers[user].resample(pcm, frame.sample_rate, 16000)

    async def run_stt(self, audio: bytes) -> AsyncIterator[Frame | None]:
        user = self._user_id
        if user not in self._streams:
            stream = STTStream(
                self._credentials,
                language=self._settings.language or "auto",
                force_whisper=self._settings.model == "whisper",
                **self._options,
            )
            self._streams[user] = stream
            await stream.start()
            self._readers[user] = asyncio.create_task(self._receive(user, stream))
        await self._streams[user].send_audio(audio)
        yield None

    async def _receive(self, user: str, stream: STTStream) -> None:
        try:
            async for event in stream:
                await self._event(user, event)
        except Exception as exc:
            await self.push_error("dTelecom recognition failed", exception=exc)

    async def _event(self, user: str, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind in ("ready", "partial_end"):
            await self.push_frame(SpeechSessionFrame(user, event))
            if (
                kind == "partial_end"
                and event.get("reason") in {"discarded", "replaced", "reconfigured"}
                and user in self._speaking
                and self._speaking[user] == event.get("utterance_id")
            ):
                await self._end_turn(user)
            return
        if kind not in ("transcription_partial", "transcription") or not event.get(
            "text"
        ):
            return
        final = kind == "transcription" and event.get("is_final") is True
        if self._propose:
            if not self._speaking:
                await self.push_frame(ProposedUserStartedSpeakingFrame())
            if not final or user not in self._speaking:
                self._speaking[user] = event.get("utterance_id")
        language = event.get("language")
        try:
            language = Language(language) if language else None
        except ValueError:
            language = None
        fields = dict(
            text=event["text"],
            user_id=user,
            timestamp=time_now_iso8601(),
            language=language,
            result=event,
        )
        if final:
            await self.push_frame(TranscriptionFrame(**fields, finalized=True))
            if self._propose and (
                not event.get("utterance_id")
                or self._speaking[user] in (None, event["utterance_id"])
            ):
                await self._end_turn(user)
        else:
            await self.push_frame(InterimTranscriptionFrame(**fields))

    async def _end_turn(self, user: str) -> None:
        if user in self._speaking:
            del self._speaking[user]
            if not self._speaking:
                await self.push_frame(ProposedUserStoppedSpeakingFrame())

    async def _retire(self, user: str) -> None:
        stream = self._streams.pop(user, None)
        reader = self._readers.pop(user, None)
        self._resamplers.pop(user, None)
        if reader:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        if stream:
            await stream.close()
        await self._end_turn(user)

    async def process_frame(self, frame, direction: FrameDirection):
        if isinstance(frame, ParticipantLeftFrame):
            await self._retire(frame.user_id)
        await super().process_frame(frame, direction)

    async def _update_settings(self, delta):
        changed = await super()._update_settings(delta)
        if "language" in changed or "model" in changed:
            for stream in self._streams.values():
                await stream.set_language(
                    self._settings.language or "auto", self._settings.model == "whisper"
                )
        return changed

    async def stop(self, frame: EndFrame):
        for user in list(self._streams):
            await self._retire(user)
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame):
        for user in list(self._streams):
            await self._retire(user)
        await super().cancel(frame)


class DTelecomTTSService(TTSService):
    def __init__(
        self,
        credentials: SpeechCredentials,
        *,
        voice: str = "M5",
        language: str = "en",
        speed: float = 1.0,
        watermark: bool = False,
        input_format: str = "text",
        prefill_ms: int = 200,
        **kwargs,
    ):
        if isinstance(prefill_ms, bool) or not isinstance(prefill_ms, int):
            raise TypeError("prefill_ms must be an integer")
        if prefill_ms < 0:
            raise ValueError("prefill_ms must be non-negative")
        self._prefill_bytes = prefill_ms * 48 * 2  # Mono PCM16 at 48 samples per ms.
        super().__init__(
            sample_rate=48000,
            settings=TTSSettings(voice=voice, language=language, model=None),
            push_start_frame=True,
            push_stop_frames=True,
            **kwargs,
        )
        self._stream = TTSStream(
            credentials,
            voice=voice,
            language=language,
            speed=speed,
            watermark=watermark,
        )
        self._format = input_format
        self._active: dict[str, asyncio.Task] = {}

    async def run_tts(self, text: str, context_id: str) -> AsyncIterator[Frame | None]:
        # A dedicated producer can be cancelled without cancelling the pipeline's processor task.
        buffer: asyncio.Queue = asyncio.Queue(4)

        async def produce():
            try:
                async with aclosing(
                    self._stream.synthesize(
                        text,
                        input_format=self._format,
                        voice=self._settings.voice,
                        language=self._settings.language,
                    )
                ) as chunks:
                    pending = []
                    size = 0
                    async for pcm in chunks:
                        if pcm:
                            pending.append(pcm)
                            size += len(pcm)
                            if size >= self._prefill_bytes:
                                break
                    # Successful short requests can play as soon as synthesis ends.
                    for pcm in pending:
                        await buffer.put(pcm)
                    pending.clear()
                    async for pcm in chunks:
                        await buffer.put(pcm)
            except Exception as exc:
                await buffer.put(exc)
            await buffer.put(None)

        task = asyncio.create_task(produce())
        self._active[context_id] = task
        try:
            while not task.cancelled() and self._active.get(context_id) is task:
                wait = asyncio.create_task(buffer.get())
                try:
                    await asyncio.wait(
                        [wait, task], return_when=asyncio.FIRST_COMPLETED
                    )
                    if task.cancelled() or self._active.get(context_id) is not task:
                        break
                    item = await wait
                finally:
                    if not wait.done():
                        wait.cancel()
                        await asyncio.gather(wait, return_exceptions=True)
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield TTSAudioRawFrame(
                    audio=item, sample_rate=48000, num_channels=1, context_id=context_id
                )
        finally:
            if self._active.get(context_id) is task:
                self._active.pop(context_id)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def on_audio_context_interrupted(self, context_id: str):
        task = self._active.pop(context_id, None)
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _close(self):
        for context_id in list(self._active):
            await self.on_audio_context_interrupted(context_id)
        await self._stream.close()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._close()

    async def cancel(self, frame: CancelFrame):
        await self._close()
        await super().cancel(frame)
