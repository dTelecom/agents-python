"""dTelecom STT and TTS plugins over the shared Python speech client."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from contextlib import aclosing
from dataclasses import dataclass

from ..types import SpeechEvent, STTPartialEnd, STTReady, TranscriptionResult


def _event(message: dict) -> SpeechEvent | None:
    kind = message.get("type")
    if kind == "ready":
        smart = message.get("smart_turn")
        return STTReady(
            message.get("client_id"),
            message.get("language"),
            smart if smart in ("active", "acoustic_fallback") else None,
            message.get("finalize") is True,
        )
    if kind == "transcription_partial":
        if (
            isinstance(message.get("utterance_id"), str)
            and isinstance(message.get("text"), str)
            and isinstance(message.get("revision"), int)
            and isinstance(message.get("window_start_seconds"), (int, float))
        ):
            return TranscriptionResult(
                message["text"],
                False,
                language=message.get("language"),
                utterance_id=message["utterance_id"],
                revision=message["revision"],
                window_start_seconds=message["window_start_seconds"],
                provisional=True,
                replace_previous=True,
            )
    if kind == "partial_end" and isinstance(message.get("utterance_id"), str):
        if message.get("reason") in (
            "finalizing",
            "discarded",
            "replaced",
            "reconfigured",
        ):
            return STTPartialEnd(message["utterance_id"], message["reason"])
    if kind == "transcription" and message.get("text"):
        final = message.get("is_final") is True
        return TranscriptionResult(
            message["text"],
            final,
            language=message.get("language"),
            stt_duration=message.get("latency_ms") if final else None,
            utterance_id=message.get("utterance_id"),
        )
    if kind == "vad_event" and message.get("event") == "speech_start":
        return TranscriptionResult("", False)
    if kind == "error":
        raise RuntimeError(message.get("message") or "Speech recognition error")
    return None


class BaseSTTStream(ABC):
    """Implement the STT stream protocol by yielding typed transcription and lifecycle events."""

    @abstractmethod
    def __aiter__(self) -> AsyncIterator[SpeechEvent]: ...

    @abstractmethod
    async def send_audio(self, pcm16: bytes) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...


class _Recognition(BaseSTTStream):
    def __init__(self, wire):
        self.wire = wire

    async def __aiter__(self):
        async for packet in self.wire:
            if (event := _event(packet)) is not None:
                yield event

    async def send_audio(self, pcm16):
        await self.wire.send_audio(pcm16)

    async def set_language(self, language, *, force_whisper=False):
        await self.wire.set_language(language, force_whisper=force_whisper)

    async def finalize(self):
        return await self.wire.finalize()

    async def close(self):
        await self.wire.close()


class DTelecomSTT:
    def __init__(self, credentials, **settings):
        self.credentials, self.settings = credentials, settings

    def set_webrtc_session_id(self, session_id):
        if self.credentials.cloud:
            from dtelecom_server.speech import SpeechCredentials

            self.credentials = SpeechCredentials(
                cloud=self.credentials.cloud, webrtc_session_id=session_id
            )

    async def create_stream(self, *, language: str | None = None):
        from dtelecom_server.speech import STTStream

        settings = self.settings.copy()
        if language:
            settings["language"] = language
        stream = STTStream(self.credentials, **settings)
        try:
            await stream.start()
        except BaseException:
            await stream.close()
            raise
        return _Recognition(stream)


@dataclass(frozen=True)
class VoiceConfig:
    voice: str
    lang_code: str


_LANG_TAG = re.compile(
    r"""<lang\s+xml:lang=["']([^"']+)["']\s*>(.*?)</lang>""", re.DOTALL
)
# Eight 20 ms frames of mono PCM16 at 48 kHz give playout a seven-frame head start.
_TTS_PREFILL_BYTES = 48_000 * 2 * 160 // 1000


class DTelecomTTS:
    def __init__(
        self,
        credentials,
        *,
        voices: Mapping[str, str | VoiceConfig] | None = None,
        default_language: str | None = None,
        **settings,
    ):
        self.credentials, self.settings = credentials, settings
        self.voices = {
            key: VoiceConfig(value, key) if isinstance(value, str) else value
            for key, value in (voices or {}).items()
        }
        self.default_language = default_language or next(
            iter(self.voices), settings.get("language", "en")
        )
        if default_voice := self.voices.get(self.default_language):
            self.settings.update(
                voice=default_voice.voice, language=default_voice.lang_code
            )
        self._wire = None

    def set_webrtc_session_id(self, session_id):
        if self.credentials.cloud:
            from dtelecom_server.speech import SpeechCredentials

            self.credentials = SpeechCredentials(
                cloud=self.credentials.cloud, webrtc_session_id=session_id
            )

    def _stream(self):
        from dtelecom_server.speech import TTSStream

        if self._wire is None:
            self._wire = TTSStream(self.credentials, **self.settings)
        return self._wire

    @staticmethod
    def clean_text(text: str) -> str:
        return _LANG_TAG.sub(lambda m: m.group(2), text)

    async def synthesize(self, text: str, *, language: str | None = None):
        chunks = []
        offset = 0
        lang = language or self.default_language
        for tag in _LANG_TAG.finditer(text):
            chunks.extend(
                [(text[offset : tag.start()], lang), (tag.group(2), tag.group(1))]
            )
            offset = tag.end()
        chunks.append((text[offset:], lang))
        for piece, segment_language in chunks:
            if not piece.strip():
                continue
            voice = self.voices.get(segment_language) or self.voices.get(
                self.default_language
            )
            request = self._buffered_request(
                piece.strip(),
                language=voice.lang_code if voice else segment_language,
                voice=voice.voice if voice else None,
            )
            async with aclosing(request):
                async for packet in request:
                    yield packet

    async def _buffered_request(self, text: str, **options) -> AsyncIterator[bytes]:
        wire = self._stream().synthesize(text, **options)
        async with aclosing(wire):
            pending = []
            size = 0
            async for packet in wire:
                if packet:
                    pending.append(packet)
                    size += len(packet)
                    if size >= _TTS_PREFILL_BYTES:
                        break
            # A short utterance can finish before the reserve fills.
            for packet in pending:
                yield packet
            pending.clear()
            async for packet in wire:
                yield packet

    def synthesize_ssml(self, document: str):
        return self._buffered_request(document, input_format="ssml")

    async def close(self):
        if self._wire:
            try:
                await self._wire.close()
            finally:
                self._wire = None
