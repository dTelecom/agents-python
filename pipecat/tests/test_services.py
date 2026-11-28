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

    class Speech:
        async def synthesize(self, text, **kwargs):
            try:
                yield text.encode()
                if text == "old":
                    await asyncio.Event().wait()
            finally:
                if text == "old":
                    clear.set()

    tts._stream = Speech()
    async with aclosing(tts.run_tts("old", "old-id")) as first:
        assert (await anext(first)).audio == b"old"
        await tts.on_audio_context_interrupted("old-id")
        assert clear.is_set()
        assert await anext(first, None) is None
    frames = [frame async for frame in tts.run_tts("new", "new-id")]
    assert [(f.audio, f.context_id, f.sample_rate) for f in frames] == [
        (b"new", "new-id", 48000)
    ]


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
