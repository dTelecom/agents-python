import asyncio
import unittest

from dtelecom_agents import (
    AgentTool,
    ContextManager,
    LLMChunk,
    Pipeline,
    SentenceSplitter,
    STTPartialEnd,
    STTReady,
    ToolCallResult,
    TranscriptionResult,
)


class Output:
    def __init__(self):
        self.data = []
        self.started = asyncio.Event()
        self.cleared = 0

    async def write(self, pcm):
        self.data.append(pcm)
        self.started.set()

    async def drain(self):
        pass

    def clear(self):
        self.cleared += 1


class LLM:
    def __init__(self, chunks):
        self.rounds = iter(chunks)
        self.calls = []

    async def chat(self, messages, options):
        self.calls.append((messages, options))
        for value in next(self.rounds):
            yield value


class Speech:
    def __init__(self):
        self.text = []
        self.cancelled = asyncio.Event()

    async def synthesize(self, text, *, language=None):
        self.text.append((text, language))
        yield text.encode()
        if "blocked" in text:
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled.set()

    async def synthesize_ssml(self, doc):
        yield doc.encode()


def pipeline(llm, *, tts=None, **opts):
    return Pipeline(
        stt=object(),
        llm=llm,
        tts=tts,
        instructions="Be helpful",
        audio_output=Output(),
        **opts,
    )


class Cases(unittest.IsolatedAsyncioTestCase):
    async def test_tools_and_metrics(self):
        tool = AgentTool(
            {
                "type": "function",
                "function": {"name": "number", "parameters": {"type": "object"}},
            },
            lambda args, ctx: {"result": args["n"] + 1},
        )
        call = ToolCallResult("id-1", "number", '{"n":4}')
        llm = LLM(
            [
                [LLMChunk("tool_call", tool_call=call)],
                [LLMChunk("segment", "five", "en")],
            ]
        )
        stream = Speech()
        p = pipeline(llm, tools=[tool], tts=stream)
        metrics = []
        p.on("metrics", metrics.append)
        await p.transcribe("amy", TranscriptionResult("count", True, stt_duration=30))
        await p.wait_until_idle()
        self.assertEqual(stream.text, [("five", "en")])
        self.assertIn("5", llm.calls[1][0][-1]["content"])
        self.assertEqual(llm.calls[1][0][-1]["tool_call_id"], "id-1")
        self.assertEqual(metrics[0].speaker, "amy")
        self.assertEqual(metrics[0].tool_calls, 1)
        self.assertGreaterEqual(metrics[0].overall_ms, 30)
        await p.stop()

    async def test_barge_and_next_speaker(self):
        llm = LLM(
            [[LLMChunk("token", "blocked sentence")], [LLMChunk("token", "next")]]
        )
        stream = Speech()
        p = pipeline(llm, tts=stream)
        interrupted, responses = [], []
        p.on("interrupted", lambda: interrupted.append(1))
        p.on("response", responses.append)
        await p.transcribe("amy", TranscriptionResult("start", True))
        await asyncio.wait_for(p.output.started.wait(), 1)
        await p.transcribe("bob", TranscriptionResult("wait", False))
        self.assertTrue(stream.cancelled.is_set())
        await p.transcribe("bob", TranscriptionResult("wait please", True))
        await p.wait_until_idle()
        self.assertEqual(interrupted, [1])
        self.assertEqual(responses, ["next"])
        self.assertEqual(llm.calls[-1][0][-1]["content"], "[bob]: wait please")
        await p.stop()

    async def test_no_interruption_while_thinking_and_latest_final_wins(self):
        entered = asyncio.Event()
        stopped = asyncio.Event()

        class Slow:
            async def chat(self, messages, options):
                text = messages[-1]["content"]
                if "first" in text:
                    entered.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        await asyncio.sleep(0.02)
                        stopped.set()
                yield LLMChunk("token", text)

        p = pipeline(Slow())
        interrupted, responses = [], []
        p.on("interrupted", lambda: interrupted.append(1))
        p.on("response", responses.append)
        await p.transcribe("user", TranscriptionResult("first", True))
        await entered.wait()
        await asyncio.gather(
            p.transcribe("user", TranscriptionResult("second", True)),
            p.transcribe("user", TranscriptionResult("third", True)),
        )
        await p.wait_until_idle()
        self.assertTrue(stopped.is_set())
        self.assertEqual(responses, ["[user]: third"])
        self.assertEqual(interrupted, [])
        await p.stop()

    async def test_addressed_and_interim_events(self):
        events = []
        p = pipeline(
            LLM([[LLMChunk("token", "yes")]]),
            respond_mode="addressed",
            agent_name="Agent",
            name_variants=["bot"],
            before_respond=lambda speaker, text: speaker == "sam",
        )
        for name in ("stt_ready", "partial_end", "transcription_partial", "response"):
            p.on(name, lambda *args, n=name: events.append(n))
        await p.transcribe("sam", STTReady(smart_turn="acoustic_fallback"))
        await p.transcribe("sam", TranscriptionResult("bot", False, provisional=True))
        await p.transcribe("sam", STTPartialEnd("u1", "replaced"))
        await p.transcribe("sam", TranscriptionResult("hello", True))
        await p.transcribe("alice", TranscriptionResult("bot!", True))
        await p.transcribe("sam", TranscriptionResult("bot!", True))
        await p.wait_until_idle()
        self.assertEqual(
            events, ["stt_ready", "transcription_partial", "partial_end", "response"]
        )
        await p.stop()

    async def test_ssml_is_single_document(self):
        p = pipeline(LLM([]), tts=Speech())
        await p.say("hello", ssml="<speak>hello.</speak>")
        self.assertEqual(p.output.data, [b"<speak>hello.</speak>"])
        await p.stop()

    async def test_context_snapshot_and_atomic_tool_exchange(self):
        manager = ContextManager("system", max_context_tokens=2, recent_turns_to_keep=1)
        manager.add_user_turn("u", "old")
        manager.add_tool_exchange("", [(ToolCallResult("i", "fn", "{}"), "ok")])

        class Slow:
            async def chat(self, *args):
                manager.add_agent_turn("new")
                yield LLMChunk("token", "old summary")

        await manager.summarize(Slow())
        msgs = manager.build_messages()
        self.assertEqual(
            [m["role"] for m in msgs],
            ["system", "system", "assistant", "tool", "assistant"],
        )
        self.assertEqual(msgs[-1]["content"], "new")

    def test_splitter_multilingual_and_decimal(self):
        split = SentenceSplitter()
        self.assertEqual(split.push("Dr. Xu quoted $0."), [])
        self.assertEqual(
            split.push("004 and version 4.2.1. Hello"),
            ["Dr. Xu quoted $0.004 and version 4.2.1."],
        )
        self.assertEqual(split.flush(), "Hello")


class EdgeCases(unittest.IsolatedAsyncioTestCase):
    async def test_tool_errors_timeout_and_bounded_rounds(self):
        async def block(args, context):
            await asyncio.Event().wait()

        tool = AgentTool(
            {"type": "function", "function": {"name": "wait", "parameters": {}}},
            block,
            timeout=0.002,
        )
        bad = ToolCallResult("a", "wait", "{")
        wait = ToolCallResult("b", "wait", "{}")
        llm = LLM(
            [[LLMChunk("tool_call", tool_call=call)] for call in (bad, wait, wait)]
            + [[LLMChunk("token", "done")]]
        )
        p = pipeline(llm, tools=[tool])
        await p.transcribe("user", TranscriptionResult("check", True))
        await p.wait_until_idle()
        self.assertEqual(len(llm.calls), 4)
        self.assertEqual(llm.calls[-1][1].tool_choice, "none")
        messages = llm.calls[-1][0]
        self.assertEqual(sum(m["role"] == "tool" for m in messages), 3)
        self.assertIn("timed out", messages[-1]["content"])
        await p.stop()

    async def test_bare_tool_leaves_answer_to_application(self):
        llm = LLM(
            [[LLMChunk("tool_call", tool_call=ToolCallResult("a", "custom", "{}"))]]
        )
        p = pipeline(
            llm,
            tools=[
                {"type": "function", "function": {"name": "custom", "parameters": {}}}
            ],
        )
        out = []
        p.on("tool_call", out.append)
        await p.transcribe("user", TranscriptionResult("question", True))
        await p.wait_until_idle()
        self.assertEqual([c.name for c in out], ["custom"])
        self.assertEqual(len(llm.calls), 1)
        await p.stop()

    async def test_speaker_stream_isolation_and_teardown(self):
        class Recognizer:
            def __init__(self):
                self.q = asyncio.Queue()
                self.closed = False
                self.languages = []

            async def __aiter__(self):
                while True:
                    yield await self.q.get()

            async def close(self):
                self.closed = True

            async def set_language(self, code, *, force_whisper=False):
                self.languages.append((code, force_whisper))

        class STT:
            async def create_stream(self, *, language=None):
                return Recognizer()

        llm = LLM([])
        p = Pipeline(stt=STT(), llm=llm, audio_output=Output(), instructions="listen")
        events = []
        ready = asyncio.Event()

        def partial(who, e):
            events.append((who, e.utterance_id, e.revision))
            if len(events) == 2:
                ready.set()

        p.on("transcription_partial", partial)
        await p.set_stt_language("fr", force_whisper=True)
        a, b = await asyncio.gather(p.add_participant("a"), p.add_participant("b"))
        self.assertEqual(a.languages, [("fr", True)])
        for stream in (a, b):
            await stream.q.put(
                TranscriptionResult(
                    "same", False, utterance_id="u", revision=1, provisional=True
                )
            )
        await asyncio.wait_for(ready.wait(), 1)
        self.assertEqual(sorted(events), [("a", "u", 1), ("b", "u", 1)])
        await p.remove_participant("a")
        self.assertTrue(a.closed)
        self.assertFalse(b.closed)
        await p.stop()
        self.assertTrue(b.closed)

    async def test_successful_empty_response_is_retried(self):
        llm = LLM([[LLMChunk("done")], [LLMChunk("token", "result")]])
        p = pipeline(llm)
        results = []
        p.on("response", results.append)
        await p.transcribe("a", TranscriptionResult("try", True))
        await p.wait_until_idle()
        self.assertEqual(results, ["result"])
        self.assertEqual(len(llm.calls), 2)
        await p.stop()


class Warmup(unittest.IsolatedAsyncioTestCase):
    async def test_warmup_and_cancellation(self):
        class L(LLM):
            def __init__(self):
                super().__init__([[LLMChunk("token", "hi")]])
                self.warms = []

            async def warmup(self, instructions):
                self.warms.append(instructions)
                await asyncio.sleep(0.005)

        l = L()
        p = pipeline(l)
        p.warmup()
        p.warmup()
        await p.transcribe("speaker", TranscriptionResult("ask", True))
        await p.wait_until_idle()
        self.assertEqual(l.warms, ["Be helpful"])
        await p.stop()
