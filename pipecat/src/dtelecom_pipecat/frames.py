from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import DataFrame


@dataclass
class SpeechSessionFrame(DataFrame):
    """Provider readiness and partial retirement, scoped to an input participant."""

    user_id: str
    event: dict[str, Any]


@dataclass
class ParticipantLeftFrame(DataFrame):
    """End recognition for the specified participant on room leave."""

    user_id: str
