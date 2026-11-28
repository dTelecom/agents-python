"""Pipecat audio and application messages in a dTelecom room (rtc extra)."""

import asyncio
import json

from dtelecom_rtc import AudioFrame, AudioSource, Room
from pipecat.frames.frames import (
    InputTransportMessageFrame,
    InterruptionFrame,
    UserAudioRawFrame,
)
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams

from .frames import ParticipantLeftFrame


class DTelecomTransport(BaseTransport):
    def __init__(
        self,
        url: str,
        token: str,
        *,
        fallback_urls=(),
        params: TransportParams | None = None,
        message_topic: str = "pipecat.app",
        room: Room | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.room = room if room is not None else Room()
        self._url, self._token, self._urls = url, token, tuple(fallback_urls)
        self.message_topic = message_topic
        self._started: set[str] = set()
        self._participants: set[str] = set()
        self._lock = asyncio.Lock()
        self._stopping = False
        params = params or TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=48000,
        )
        self._in = _Input(self, params)
        self._out = _Output(self, params)
        for event in (
            "on_client_connected",
            "on_client_disconnected",
            "on_room_disconnected",
        ):
            self._register_event_handler(event)
        self.room.on("participant_connected", self._connected)
        self.room.on("reconnected", self._reconcile_participants)
        self.room.on("participant_disconnected", self._left)
        self.room.on("disconnected", self._disconnected)
        self.room.on("track_subscribed", self._in.subscribed)
        self.room.on("track_unsubscribed", self._in.unsubscribed)
        self.room.on("data_received", self._in.message)

    def input(self):
        return self._in

    def output(self):
        return self._out

    def update_connection_token(self, token: str, fallback_urls=None):
        self._token = token
        if fallback_urls is not None:
            self._urls = tuple(fallback_urls)
        self.room.update_connection_token(token, fallback_urls)

    async def _acquire(self, owner):
        async with self._lock:
            if not self._started:
                self._stopping = False
                await self.room.connect(
                    self._url, self._token, fallback_urls=self._urls
                )
            self._started.add(owner)

    async def _release(self, owner):
        async with self._lock:
            if owner not in self._started:
                return
            self._started.remove(owner)
            if not self._started:
                self._stopping = True
                await self.room.disconnect()

    def _connected(self, participant):
        identity = participant.identity
        if identity not in self._participants:
            self._participants.add(identity)
            return self._call_event_handler("on_client_connected", identity)

    def _left(self, participant):
        # The RTC client rebuilds its local roster during transport recovery.
        # Keep the speaker's recognition session until the new roster is known.
        if self.room.state != "reconnecting":
            return self._departed(participant.identity)

    async def _departed(self, identity):
        if identity not in self._participants:
            return
        self._participants.remove(identity)
        if not self._stopping and "input" in self._started:
            await self._in.push_frame(ParticipantLeftFrame(identity))
        await self._call_event_handler("on_client_disconnected", identity)

    async def _reconcile_participants(self):
        present = {peer.identity for peer in self.room.remote_participants.values()}
        for identity in self._participants - present:
            await self._departed(identity)

    async def _disconnected(self, reason):
        await self._call_event_handler("on_room_disconnected", reason)
        if not self._stopping and self._started:
            await self._in.push_error(
                "dTelecom room disconnected", force_treat_as_permanent=True
            )


class _Input(BaseInputTransport):
    def __init__(self, transport, params):
        super().__init__(params)
        self.transport = transport
        self._readers = {}
        self._ready = asyncio.Event()

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self._ready.set()
        await self.transport._acquire("input")

    def subscribed(self, track, publication, participant):
        if self._params.audio_in_enabled:
            self.unsubscribed(track, publication, participant)
            self._readers[publication.sid] = asyncio.create_task(
                self._receive(track, participant)
            )

    def unsubscribed(self, track, publication, participant):
        task = self._readers.pop(publication.sid, None)
        if task:
            task.cancel()

    async def _receive(self, track, participant):
        try:
            await self._ready.wait()
            async for pcm in track.stream(sample_rate=self.sample_rate):
                await self.push_audio_frame(
                    UserAudioRawFrame(
                        audio=pcm.data,
                        sample_rate=pcm.sample_rate,
                        num_channels=pcm.channels,
                        user_id=participant.identity,
                    )
                )
        except Exception as exc:
            await self.push_error("Could not receive room audio", exception=exc)

    async def message(self, data, participant, kind, topic):
        if topic != self.transport.message_topic or participant is None:
            return
        try:
            payload = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            return
        await self.push_frame(
            InputTransportMessageFrame(
                {"sender": participant.identity, "message": payload}
            )
        )

    async def _close(self):
        self._ready.clear()
        tasks = list(self._readers.values())
        self._readers.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.transport._release("input")

    async def stop(self, frame):
        await self._close()
        await super().stop(frame)

    async def cancel(self, frame):
        await self._close()
        await super().cancel(frame)


class _Output(BaseOutputTransport):
    def __init__(self, transport, params):
        super().__init__(params)
        self.transport = transport
        self._source = None
        self._publication = None

    async def start(self, frame):
        await super().start(frame)
        await self.transport._acquire("output")
        if self._params.audio_out_enabled:
            self._source = AudioSource(
                self.sample_rate, self._params.audio_out_channels
            )
            self._publication = await self.transport.room.publish_audio(
                "agent", self._source
            )
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame):
        if self._source is None:
            return False
        await self._source.capture_frame(
            AudioFrame(frame.audio, frame.sample_rate, frame.num_channels)
        )
        return True

    async def send_message(self, frame):
        await self.transport.room.publish_data(
            json.dumps(frame.message), topic=self.transport.message_topic
        )

    async def process_frame(self, frame, direction):
        if isinstance(frame, InterruptionFrame) and self._source:
            self._source.clear_queue()
        await super().process_frame(frame, direction)

    async def _close(self, *, drain: bool):
        source, self._source = self._source, None
        publication, self._publication = self._publication, None
        try:
            if source and drain and self.transport.room.is_connected:
                # The source buffers at most 400ms. A lost peer must not strand teardown.
                try:
                    await asyncio.wait_for(source.drain(), timeout=1)
                except TimeoutError:
                    source.clear_queue()
            if publication and "input" in self.transport._started:
                await self.transport.room.unpublish_audio(publication)
        finally:
            if source:
                source.close()
            await self.transport._release("output")

    async def stop(self, frame):
        try:
            await super().stop(frame)
        finally:
            await self._close(drain=True)

    async def cancel(self, frame):
        try:
            await super().cancel(frame)
        finally:
            await self._close(drain=False)
