"""Plugin contracts. PCM frames contain signed 16-bit little-endian samples."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeAlias, TypedDict

Message: TypeAlias = dict[str, Any]
AgentState: TypeAlias = Literal["idle", "listening", "thinking", "speaking"]
RespondMode: TypeAlias = Literal["always", "addressed"]


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    is_final: bool
    confidence: float | None = None
    language: str | None = None
    stt_duration: float | None = None
    utterance_id: str | None = None
    revision: int | None = None
    window_start_seconds: float | None = None
    provisional: bool = False
    replace_previous: bool = False


@dataclass(frozen=True)
class STTPartialEnd:
    utterance_id: str
    reason: str


@dataclass(frozen=True)
class STTReady:
    client_id: str | None = None
    language: str | None = None
    smart_turn: str | None = None
    finalize: bool = False


SpeechEvent: TypeAlias = TranscriptionResult | STTPartialEnd | STTReady


class STTStream(Protocol):
    def __aiter__(self) -> AsyncIterator[SpeechEvent]: ...
    async def send_audio(self, pcm16: bytes) -> None: ...
    async def close(self) -> None: ...


class STTPlugin(Protocol):
    async def create_stream(self, *, language: str | None = None) -> STTStream: ...


@dataclass(frozen=True)
class ToolCallResult:
    id: str
    name: str
    arguments: str

    def to_wire(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


class ToolDefinition(TypedDict):
    type: Literal["function"]
    function: dict[str, Any]


@dataclass(frozen=True)
class ToolContext:
    call: ToolCallResult


ToolHandler: TypeAlias = Callable[[dict[str, Any], ToolContext], Awaitable[Any] | Any]


@dataclass(frozen=True)
class AgentTool:
    definition: ToolDefinition
    handler: ToolHandler
    timeout: float = 30.0


Tool: TypeAlias = ToolDefinition | AgentTool


@dataclass(frozen=True)
class LLMChunk:
    type: Literal["token", "segment", "tool_call", "done"]
    text: str = ""
    language: str | None = None
    tool_call: ToolCallResult | None = None
    usage: Mapping[str, int] | None = None


@dataclass(frozen=True)
class LLMChatOptions:
    plain_text: bool = False
    max_tokens: int | None = None
    tools: tuple[ToolDefinition, ...] = ()
    tool_choice: Literal["auto", "none"] | None = None


class LLMPlugin(Protocol):
    def chat(
        self, messages: list[Message], options: LLMChatOptions = ...
    ) -> AsyncIterator[LLMChunk]: ...


class TTSPlugin(Protocol):
    def synthesize(
        self, text: str, *, language: str | None = None
    ) -> AsyncIterator[bytes]: ...


class AudioSink(Protocol):
    async def write(self, pcm: bytes) -> None: ...
    async def drain(self) -> None: ...
    def clear(self) -> None: ...


@dataclass(frozen=True)
class TurnMetrics:
    speaker: str
    stt_ms: float
    queue_ms: float
    prepare_ms: float
    ttft_ms: float | None
    llm_ms: float | None
    tts_ms: float | None
    overall_ms: float | None
    tool_ms: float
    tool_calls: int
