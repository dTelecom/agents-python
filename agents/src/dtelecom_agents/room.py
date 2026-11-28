"""Room lifecycle and PCM adapters used by the standalone agent."""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path
from time import time
from uuid import uuid4

from .types import STTStream


class RoomConnection:
    def __init__(self, room=None):
        if room is None:
            from dtelecom_rtc import Room

            room = Room()
        self.room = room
        self.session_id: str | None = None
        self._issuer = None
        self._renewal: asyncio.Task | None = None
        self._owned = False

    async def connect(
        self,
        room: str,
        *,
        identity: str = "agent",
        name: str | None = None,
        cloud=None,
        token: str | None = None,
        ws_url: str | None = None,
        fallback_urls=(),
        ttl: str | float = "6h",
        api_key=None,
        api_secret=None,
        on_error=None,
        on_grant=None,
    ):
        if token is not None or ws_url is not None:
            if not token or not ws_url:
                raise ValueError("A pre-issued room grant needs both token and ws_url")
            if cloud is not None or api_key or api_secret:
                raise ValueError("Choose a pre-issued grant or a Cloud issuer")
        else:
            if cloud is None:
                from dtelecom_server import CloudClient

                cloud = CloudClient(api_key, api_secret)
                self._owned = True
            self._issuer = cloud
            grant = await cloud.create_token(
                room, identity, name=name or identity, ttl=ttl
            )
            self.session_id = grant.session_id
            if on_grant:
                on_grant(self.session_id)
            ws_url, token, fallback_urls = (
                grant.ws_url,
                grant.token,
                grant.fallback_urls,
            )
        await self.room.connect(ws_url, token, fallback_urls=fallback_urls)
        if self._issuer:
            self._renewal = asyncio.create_task(
                self._renew(grant.expires_at.timestamp(), on_error)
            )

    async def _renew(self, expires, on_error):
        duration = max(60, round((expires - time()) / 60) * 60)
        while True:
            await asyncio.sleep(max(0.1, expires - time() - min(600, duration / 2)))
            while True:
                try:
                    grant = await self._issuer.extend_token(self.session_id, duration)
                    self.room.update_connection_token(grant.token, grant.fallback_urls)
                    expires = grant.expires_at.timestamp()
                    break
                except Exception as exc:
                    if on_error:
                        await on_error(exc)
                    if (
                        getattr(exc, "status", None) in (404, 409)
                        or time() + 15 > expires + 50
                    ):
                        return
                    await asyncio.sleep(15)

    async def close(self):
        if self._renewal:
            self._renewal.cancel()
            await asyncio.gather(self._renewal, return_exceptions=True)
        try:
            await self.room.disconnect()
        finally:
            if self._owned and self._issuer:
                await self._issuer.aclose()


class AudioOutput:
    def __init__(self, source):
        self.source = source
        self.dump_dir: Path | None = None
        self._writer: wave.Wave_write | None = None

    async def write(self, pcm: bytes):
        from dtelecom_rtc import AudioFrame

        await self.source.capture_frame(AudioFrame(pcm, 48000, 1))
        if self.dump_dir:
            if not self._writer:
                self.dump_dir.mkdir(parents=True, exist_ok=True)
                self._writer = wave.open(
                    str(self.dump_dir / f"reply-{uuid4().hex}.wav"), "wb"
                )
                self._writer.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            self._writer.writeframesraw(pcm)

    async def drain(self):
        await self.source.drain()
        self._close_dump()

    def clear(self):
        self.source.clear_queue()
        self._close_dump()

    def _close_dump(self):
        if self._writer:
            self._writer.close()
            self._writer = None


class AudioInput:
    """Forward one remote track's 16 kHz mono PCM samples to one recognition stream."""

    @staticmethod
    async def pipe(track, stream: STTStream):
        frames = track.stream(sample_rate=16000)
        try:
            async for frame in frames:
                await stream.send_audio(frame.data)
        finally:
            if close := getattr(frames, "aclose", None):
                await close()
