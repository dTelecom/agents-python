import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from dtelecom_agents import LLMChunk
from dtelecom_agents.memory import RoomMemory
from dtelecom_agents.providers import OpenAILLM, OpenRouterLLM
from dtelecom_agents.providers.speech import _event


def packet(delta):
    return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n"


class Providers(unittest.IsolatedAsyncioTestCase):
    async def test_fragmented_tools_usage(self):
        body = packet(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "i",
                        "function": {"name": "find", "arguments": '{"q"'},
                    }
                ]
            }
        )
        body += packet({"tool_calls": [{"index": 0, "function": {"arguments": ":0}"}}]})
        body += 'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":4}}\n\ndata: [DONE]\n\n'
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text=body))
        ) as client:
            llm = OpenAILLM("example", "model", client=client)
            chunks = [c async for c in llm.chat([])]
            self.assertEqual(chunks[0].tool_call.arguments, '{"q":0}')
            self.assertEqual(chunks[-1].usage["completion_tokens"], 4)

    async def test_openrouter_routing_and_multilingual(self):
        requests = []

        def reply(req):
            requests.append(json.loads(req.content))
            body = packet({"content": '{"segments":[{"lang":"en","text":"hello"},'})
            body += (
                packet({"content": '{"lang":"es","text":"hola"}]}'})
                + "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            llm = OpenRouterLLM(
                "example",
                "model",
                client=client,
                temperature=None,
                reasoning_effort="low",
                provider_routing={"require_parameters": True},
                response_format={"type": "json_schema"},
            )
            chunks = [c async for c in llm.chat([])]
            self.assertEqual([c.language for c in chunks[:-1]], ["en", "es"])
            self.assertEqual(requests[0]["reasoning_effort"], "low")
            self.assertNotIn("temperature", requests[0])

    async def test_openai_failure_status_and_incomplete_stream(self):
        for status, body, error in (
            (429, "limited", httpx.HTTPStatusError),
            (200, packet({"content": "hi"}), ConnectionError),
            (200, 'data: {"error":{"message":"failed"}}\n', RuntimeError),
        ):
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda r: httpx.Response(status, text=body)
                )
            ) as client:
                with self.assertRaises(error):
                    _ = [
                        c
                        async for c in OpenAILLM(
                            "example", "model", client=client
                        ).chat([])
                    ]

    def test_speech_wire_events(self):
        self.assertFalse(
            _event({"type": "ready", "smart_turn": "acoustic_fallback"}).finalize
        )
        self.assertIsNone(
            _event({"type": "transcription_partial", "text": "incomplete"})
        )
        self.assertTrue(
            _event(
                {
                    "type": "transcription_partial",
                    "utterance_id": "u",
                    "revision": 1,
                    "window_start_seconds": 0,
                    "text": "new",
                }
            ).provisional
        )
        self.assertEqual(
            _event(
                {
                    "type": "transcription",
                    "is_final": True,
                    "text": "one",
                    "latency_ms": 13,
                }
            ).stt_duration,
            13,
        )

    async def test_memory_is_scoped_and_persistent(self):
        class Embed:
            async def embed(self, text):
                return [1.0, 0.0] if "cat" in text else [0.0, 1.0]

        class Summarize:
            async def chat(self, *args):
                yield LLMChunk("token", "cat summary")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.db"
            a = RoomMemory("team", path, embedder=Embed())
            await a.store_turn("u", "cat", False)
            await a.end_session(Summarize())
            await a.close()
            a = RoomMemory("team", path, embedder=Embed())
            self.assertIn("cat summary", await a.search_relevant("cat"))
            b = RoomMemory("other-team", path, embedder=Embed())
            self.assertEqual(await b.search_relevant("cat"), "")
            await a.close()
            await b.close()


class SpeechRouting(unittest.IsolatedAsyncioTestCase):
    async def test_each_request_prefills_by_pcm_duration_then_streams(self):
        from dtelecom_agents.providers import DTelecomTTS

        # Unequal packet lengths exercise a duration threshold independent of packet count.
        packets = [bytes([i]) * n for i, n in enumerate([7680, 5760, 1920, 320, 640])]
        reads = []

        class Wire:
            async def synthesize(self, text, **options):
                for packet in packets:
                    reads.append(text)
                    yield packet

        provider = DTelecomTTS(None)
        provider._wire = Wire()
        stream = provider.synthesize('one <lang xml:lang="es">dos</lang>')
        for text in ("one", "dos"):
            reads.clear()
            self.assertEqual(await anext(stream), packets[0])
            self.assertEqual(reads, [text] * 3)
            self.assertEqual([await anext(stream) for _ in range(4)], packets[1:])
            self.assertEqual(reads, [text] * 5)
        self.assertEqual([p async for p in stream], [])

    async def test_cancel_during_prefill_discards_audio_and_closes_wire(self):
        from dtelecom_agents.providers import DTelecomTTS

        waiting, closed = asyncio.Event(), asyncio.Event()

        class Wire:
            async def synthesize(self, text, **options):
                try:
                    yield bytes(1920)
                    waiting.set()
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        provider = DTelecomTTS(None)
        provider._wire = Wire()
        first = asyncio.create_task(anext(provider.synthesize("interrupted")))
        await asyncio.wait_for(waiting.wait(), timeout=2)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertTrue(closed.is_set())

    async def test_failed_ssml_request_does_not_play_partial_prefill(self):
        from dtelecom_agents.providers import DTelecomTTS

        class Wire:
            async def synthesize(self, document, **options):
                yield bytes(1920)
                raise ConnectionError("synthesis stopped")

        provider = DTelecomTTS(None)
        provider._wire = Wire()
        with self.assertRaises(ConnectionError):
            await anext(provider.synthesize_ssml("<speak>Hello</speak>"))

    async def test_voice_config_maps_language_and_keeps_ssml_whole(self):
        from types import SimpleNamespace

        from dtelecom_agents.providers import DTelecomTTS, VoiceConfig

        class Wire:
            def __init__(self):
                self.requests = []

            async def synthesize(self, text, **opts):
                self.requests.append((text, opts))
                yield b"pcm"

        t = DTelecomTTS(
            SimpleNamespace(cloud=None),
            voices={
                "en": VoiceConfig("voice1", "en-us"),
                "es": VoiceConfig("voice2", "es"),
            },
        )
        wire = t._wire = Wire()
        self.assertEqual(
            [x async for x in t.synthesize('One <lang xml:lang="es">dos</lang>')],
            [b"pcm", b"pcm"],
        )
        self.assertEqual(wire.requests[0][1], {"language": "en-us", "voice": "voice1"})
        self.assertEqual(wire.requests[1][1]["voice"], "voice2")
        doc = "<speak>One. Two.</speak>"
        _ = [x async for x in t.synthesize_ssml(doc)]
        self.assertEqual(wire.requests[-1], (doc, {"input_format": "ssml"}))
