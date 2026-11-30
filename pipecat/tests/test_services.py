import asyncio
from contextlib import aclosing
from unittest.mock import AsyncMock

import pytest
from dtelecom_pipecat import DTelecomSTTService, DTelecomTTSService
from dtelecom_pipecat.frames import SpeechSessionFrame
from dtelecom_server.speech import SpeechCredentials
from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
)


def credentials():
    return SpeechCredentials(server_url="wss://example.test", session_key="single-use")


@pytest.mark.asyncio
async def test_two_speakers_keep_distinct_revisions_and_one_turn():
    service = DTelecomSTTService(credentials(), propose_turns=True)
    service.push_frame = AsyncMock()
    for user in ("a", "b"):
        await service._event(
            user,
            {
                "type": "transcription_partial",
                "text": user,
                "utterance_id": "one",
                "revision": 1,
            },
        )
    await service._event(
        "a", {"type": "transcription", "text": "first", "is_final": True}
    )
    await service._event(
        "b", {"type": "partial_end", "utterance_id": "one", "reason": "finalizing"}
    )
    await service._event(
        "b", {"type": "transcription", "text": "second", "is_final": True}
    )
    frames = [args.args[0] for args in service.push_frame.await_args_list]
    assert list(map(type, frames)) == [
        ProposedUserStartedSpeakingFrame,
        InterimTranscriptionFrame,
        InterimTranscriptionFrame,
        TranscriptionFrame,
        SpeechSessionFrame,
        TranscriptionFrame,
        ProposedUserStoppedSpeakingFrame,
    ]
    assert [f.user_id for f in frames if hasattr(f, "user_id")] == [
        "a",
        "b",
        "a",
        "b",
        "b",
    ]
    assert frames[2].result["revision"] == 1


@pytest.mark.asyncio
async def test_interrupt_context_finishes_stream_before_next_audio():
    tts = DTelecomTTSService(credentials())
    clear = asyncio.Event()
    old_audio = bytes(19_200)

    class Speech:
        async def synthesize(self, text, **kwargs):
            try:
                yield old_audio if text == "old" else b"ok"
                if text == "old":
                    await asyncio.Event().wait()
            finally:
                if text == "old":
                    clear.set()

    tts._stream = Speech()
    async with aclosing(tts.run_tts("old", "old-id")) as first:
        assert (await anext(first)).audio == old_audio
        await tts.on_audio_context_interrupted("old-id")
        assert clear.is_set()
        assert await anext(first, None) is None
    frames = [frame async for frame in tts.run_tts("new", "new-id")]
    assert [(f.audio, f.context_id, f.sample_rate) for f in frames] == [
        (b"ok", "new-id", 48000)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("options", "samples"), [({}, 9_600), ({"prefill_ms": 75}, 3_600)])
async def test_synthesis_prefills_by_bytes_for_each_request_then_streams(options, samples):
    tts = DTelecomTTSService(credentials(), **options)
    first = b"ab" * (samples - 1)
    near_threshold, fill, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Speech:
        async def synthesize(self, text, **kwargs):
            yield first
            near_threshold.set()
            await fill.wait()
            yield b"cd"
            await finish.wait()
            yield b"ef"

    tts._stream = Speech()
    for text in ("first sentence", "next sentence"):
        near_threshold.clear()
        fill.clear()
        finish.clear()
        async with aclosing(tts.run_tts(text, "same-context")) as stream:
            frame = asyncio.create_task(anext(stream))
            await asyncio.wait_for(near_threshold.wait(), 2)
            done, _ = await asyncio.wait([frame], timeout=0.02)
            assert not done
            fill.set()
            assert (await asyncio.wait_for(frame, 2)).audio == first
            assert (await asyncio.wait_for(anext(stream), 2)).audio == b"cd"
            finish.set()
            assert [f.audio async for f in stream] == [b"ef"]


@pytest.mark.asyncio
async def test_zero_prefill_forwards_first_sample_while_request_is_open():
    class Speech:
        async def synthesize(self, text, **kwargs):
            yield b"ab"
            await asyncio.Event().wait()

    tts = DTelecomTTSService(credentials(), prefill_ms=0)
    tts._stream = Speech()
    async with aclosing(tts.run_tts("hello", "ctx")) as stream:
        assert (await asyncio.wait_for(anext(stream), 2)).audio == b"ab"


@pytest.mark.parametrize(("value", "error"), [(-1, ValueError), (0.5, TypeError), (True, TypeError)])
def test_invalid_prefill(value, error):
    with pytest.raises(error, match="prefill_ms"):
        DTelecomTTSService(credentials(), prefill_ms=value)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["finish", "interrupt", "error"])
async def test_short_request_plays_only_on_successful_completion(outcome):
    tts = DTelecomTTSService(credentials())
    waiting, finish, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Speech:
        async def synthesize(self, text, **kwargs):
            try:
                yield b"ab"
                waiting.set()
                await finish.wait()
                if outcome == "error":
                    raise ConnectionError("speech stream failed")
            finally:
                closed.set()

    tts._stream = Speech()
    async with aclosing(tts.run_tts("short", "ctx")) as stream:
        frame = asyncio.create_task(anext(stream, None))
        await asyncio.wait_for(waiting.wait(), 2)
        if outcome == "interrupt":
            await tts.on_audio_context_interrupted("ctx")
            assert await asyncio.wait_for(frame, 2) is None
        else:
            finish.set()
            if outcome == "error":
                with pytest.raises(ConnectionError):
                    await asyncio.wait_for(frame, 2)
            else:
                assert (await asyncio.wait_for(frame, 2)).audio == b"ab"
                assert await anext(stream, None) is None
        assert closed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["discarded", "replaced", "reconfigured"])
async def test_retired_partial_releases_only_its_own_turn(reason):
    service = DTelecomSTTService(credentials(), propose_turns=True)
    service.push_frame = AsyncMock()
    for utterance in ("older", "current"):
        await service._event(
            "a",
            {
                "type": "transcription_partial",
                "text": "draft",
                "utterance_id": utterance,
            },
        )
    for utterance in ("older", "current"):
        await service._event(
            "a", {"type": "partial_end", "reason": reason, "utterance_id": utterance}
        )
        assert ("a" in service._speaking) == (utterance == "older")
    await service._event(
        "b", {"type": "transcription", "text": "next", "is_final": True}
    )
    frames = [call.args[0] for call in service.push_frame.await_args_list]
    assert sum(isinstance(f, ProposedUserStoppedSpeakingFrame) for f in frames) == 2
    assert sum(isinstance(f, ProposedUserStartedSpeakingFrame) for f in frames) == 2
    assert [f.text for f in frames if type(f) is TranscriptionFrame] == ["next"]
