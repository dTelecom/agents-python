import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from dtelecom_agents import VoiceAgent


class Room:
    def __init__(self):
        self.is_connected = True
        self.remote_participants = {}

    def participant_by_identity(self, identity):
        return next(
            (p for p in self.remote_participants.values() if p.identity == identity),
            None,
        )


class Lifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_rebind_same_speaker_stream_and_close_only_on_departure(self):
        room = Room()
        participant = SimpleNamespace(identity="speaker")
        room.remote_participants["initial"] = participant
        opened = 0
        streams = {}

        class Pipeline:
            async def add_participant(self, key):
                nonlocal opened
                if key not in streams:
                    opened += 1
                    streams[key] = SimpleNamespace(send_audio=AsyncMock())
                return streams[key]

            async def remove_participant(self, key):
                streams.pop(key, None)

        pipeline = Pipeline()
        pipeline.streams = streams

        class Track:
            async def stream(self, **kwargs):
                yield SimpleNamespace(data=b"pcm")
                await asyncio.Event().wait()

        agent = VoiceAgent(stt=None, llm=None, instructions="")
        agent.running = True
        agent.connection = SimpleNamespace(room=room)
        agent.pipeline = pipeline
        old, new = Track(), Track()
        await agent._subscribed(old, None, participant)
        await asyncio.sleep(0)
        await agent._unsubscribed(old, None, participant)
        room.is_connected = False
        room.remote_participants.clear()
        await agent._departed(participant)
        self.assertEqual(list(streams), ["speaker"])
        room.remote_participants["next"] = participant
        await agent._subscribed(new, None, participant)
        await agent._unsubscribed(old, None, participant)
        room.is_connected = True
        await agent._reconcile_recognizers()
        self.assertIs(agent._tracks["speaker"][0], new)
        self.assertEqual(opened, 1)
        await agent._unsubscribed(new, None, participant)
        room.remote_participants.clear()
        await agent._departed(participant)
        self.assertEqual(streams, {})

    async def test_missing_speaker_is_released_after_recovery(self):
        agent = VoiceAgent(stt=None, llm=None, instructions="")
        agent.running = True
        agent.connection = SimpleNamespace(room=Room())
        agent.pipeline = SimpleNamespace(
            streams={"gone": True}, remove_participant=AsyncMock()
        )
        await agent._reconcile_recognizers()
        agent.pipeline.remove_participant.assert_awaited_once_with("gone")
