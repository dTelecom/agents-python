# dTelecom Python voice agents

Build a speaking agent with dTelecom rooms and streaming speech on Python 3.11 or later. Use the standalone framework to run your own agent or add individual services to an existing Pipecat pipeline.

[![Agents and Pipecat tests](https://github.com/dTelecom/agents-python/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/dTelecom/agents-python/actions/workflows/check.yml)

| Package | Install | Example |
| --- | --- | --- |
| [Standalone agents on PyPI](https://pypi.org/project/dtelecom-agents/) | `python -m pip install 'dtelecom-agents[llm]'` | [Room voice agent](agents/examples/voice_agent.py) · [Agent guide](agents/README.md) |
| [Pipecat on PyPI](https://pypi.org/project/dtelecom-pipecat/) | `python -m pip install dtelecom-pipecat` for speech, or `python -m pip install 'dtelecom-pipecat[rtc]'` for room transport | [Room pipeline](pipecat/examples/room_agent.py) · [Pipecat guide](pipecat/README.md) |

## Talk to the agent

Set `DTELECOM_CLOUD_URL`, `DTELECOM_API_KEY`, `DTELECOM_API_SECRET` and `OPENROUTER_API_KEY` in your server environment. Both examples use OpenRouter for the language model. Use the same dTelecom project and room name for the agent and browser.

From the root of this checkout, run one of the following examples.

**Standalone agent**

```sh
python -m pip install 'dtelecom-agents[llm]'
python agents/examples/voice_agent.py voice-demo
```

**Pipecat room pipeline**

```sh
python -m pip install 'dtelecom-pipecat[rtc]' 'pipecat-ai[openrouter]>=1.17,<1.18'
ROOM_NAME=voice-demo python pipecat/examples/room_agent.py
```

Open the [FastAPI browser example](https://github.com/dTelecom/server-sdk-python/tree/main/examples/fastapi) with `DTELECOM_EXAMPLE_ROOM=voice-demo`. Join, enable the microphone and ask the agent a question.
