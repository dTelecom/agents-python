"""Run a Pipecat voice agent in a dTelecom room. Set ROOM_NAME to select the room."""

import asyncio
import os
from uuid import uuid4

from dtelecom_pipecat import DTelecomSTTService, DTelecomTTSService
from dtelecom_pipecat.transport import DTelecomTransport
from dtelecom_server import CloudClient
from dtelecom_server.speech import SpeechCredentials
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.openrouter.llm import OpenRouterLLMService
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.workers.runner import WorkerRunner


def voice_pipeline(source, sink, credentials):
    settings = OpenRouterLLMService.Settings(
        model=os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        system_instruction="Answer the speaker in one short sentence.",
    )
    llm = OpenRouterLLMService(
        api_key=os.environ["OPENROUTER_API_KEY"], settings=settings
    )
    turns = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=ExternalUserTurnStrategies()
        ),
    )
    return Pipeline(
        [
            source,
            DTelecomSTTService(
                credentials,
                language="en",
                partials=True,
                smart_turn=True,
                propose_turns=True,
            ),
            turns.user(),
            llm,
            DTelecomTTSService(credentials),
            sink,
            turns.assistant(),
        ]
    )


async def main():
    name = os.getenv("ROOM_NAME") or "pipecat-" + uuid4().hex[:10]
    async with CloudClient() as cloud:
        grant = await cloud.create_token(name, "assistant", ttl="15m")
        room = DTelecomTransport(
            grant.ws_url, grant.token, fallback_urls=grant.fallback_urls
        )
        credentials = SpeechCredentials(cloud=cloud, webrtc_session_id=grant.session_id)
        worker = PipelineWorker(
            voice_pipeline(room.input(), room.output(), credentials), enable_rtvi=False
        )
        runner = WorkerRunner()
        await runner.add_workers(worker)
        print(f"Join room {name} with a separate participant grant.", flush=True)
        await runner.run()


if __name__ == "__main__":
    asyncio.run(main())
