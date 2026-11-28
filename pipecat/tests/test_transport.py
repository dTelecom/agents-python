import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from dtelecom_pipecat.frames import ParticipantLeftFrame
from dtelecom_pipecat.transport import DTelecomTransport
from dtelecom_rtc import AudioFrame, AudioSource, Room


@pytest.mark.asyncio
async def test_reconnect_preserves_existing_speaker_and_retires_authoritative_departures():
    room = Room()
    transport = DTelecomTransport("wss://room.example", "test", room=room)
    transport._started.add("input")
    transport.input().push_frame = AsyncMock()
    transport._call_event_handler = AsyncMock()
    for identity in ["stays", "leaves"]:
        await transport._connected(SimpleNamespace(identity=identity))
    room.state = "reconnecting"
    assert transport._left(SimpleNamespace(identity="stays")) is None
    assert transport._left(SimpleNamespace(identity="leaves")) is None
    room.remote_participants["sid"] = SimpleNamespace(identity="stays")
    room.state = "connected"
    await transport._reconcile_participants()
    frame = transport.input().push_frame.await_args.args[0]
    assert isinstance(frame, ParticipantLeftFrame) and frame.user_id == "leaves"
    assert transport._participants == {"stays"}
    assert transport._connected(SimpleNamespace(identity="stays")) is None
    await transport._left(SimpleNamespace(identity="stays"))
    assert not transport._participants


@pytest.mark.asyncio
async def test_graceful_output_shutdown_drains_pcm_and_retires_only_its_publication():
    room = Room()
    room.state = "connected"
    room.unpublish_audio = AsyncMock()
    transport = DTelecomTransport("wss://room.example", "test", room=room)
    transport._started.update(["input", "output"])
    output = transport.output()
    source = output._source = AudioSource()
    publication = output._publication = object()
    pcm = b"\x01\0" * 960
    await source.capture_frame(AudioFrame(pcm, 48000))
    stopping = asyncio.create_task(output._close(drain=True))
    await asyncio.sleep(0)
    assert not stopping.done()
    assert source._read() == pcm
    await asyncio.wait_for(stopping, 1)
    room.unpublish_audio.assert_awaited_once_with(publication)
    assert transport._started == {"input"}
