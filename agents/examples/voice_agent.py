"""Run a dTelecom voice agent in a room shared with a browser."""

import argparse
import asyncio
import os
import signal

from dtelecom_server import CloudClient
from dtelecom_server.speech import SpeechCredentials

from dtelecom_agents import VoiceAgent
from dtelecom_agents.providers import DTelecomSTT, DTelecomTTS, OpenRouterLLM


async def main(room_name):
    finished = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, finished.set)
    async with CloudClient() as cloud:
        llm = OpenRouterLLM(
            os.environ["OPENROUTER_API_KEY"],
            os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        )
        credentials = SpeechCredentials(cloud=cloud)
        agent = VoiceAgent(
            instructions="You are a helpful voice assistant. Answer in one or two sentences.",
            stt=DTelecomSTT(credentials, partials=True),
            tts=DTelecomTTS(credentials),
            llm=llm,
        )
        agent.on("disconnected", lambda reason: finished.set())
        try:
            await agent.start(room_name, cloud=cloud)
            await agent.say("Hello! How can I help?")
            await finished.wait()
        finally:
            await agent.stop()
            await llm.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room")
    asyncio.run(main(parser.parse_args().room))
