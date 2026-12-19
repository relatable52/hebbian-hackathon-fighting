"""Provider-neutral contracts. No robot addresses or model credentials."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class Phase(StrEnum):
    READY = "ready"
    PICKUP = "pickup"
    APPROACH = "approach"
    HANDOFF = "handoff"
    LISTEN = "listen"
    REASSESS = "reassess"
    VERIFY = "verify"
    COMPLETE = "complete"
    ABORTED = "aborted"


class Action(StrEnum):
    PICKUP = "pickup_designated_key"
    APPROACH = "approach_fixture"
    HANDOFF = "handoff_audio_only"
    LISTEN = "observe_audio"
    REASSESS = "reassess"
    VERIFY = "verify_independently"
    ABORT = "abort"


class Mode(StrEnum):
    AV = "audio_visual"
    AUDIO = "audio_only"


@dataclass(frozen=True)
class AudioWindow:
    pcm16: bytes
    sample_rate: int
    start_monotonic_ns: int
    end_monotonic_ns: int
    source: str
    channels: int = 1

    def __post_init__(self):
        if not 8_000 <= self.sample_rate <= 48_000 or self.channels != 1:
            raise ValueError("Use mono PCM16 at 8–48 kHz")
        if not self.pcm16 or len(self.pcm16) % 2:
            raise ValueError("Invalid PCM16 window")
        if self.end_monotonic_ns < self.start_monotonic_ns:
            raise ValueError("Invalid timestamps")

    @property
    def duration_s(self) -> float:
        return len(self.pcm16) / (2 * self.sample_rate)


@dataclass(frozen=True)
class Observation:
    phase: Phase
    mode: Mode
    audio: AudioWindow
    images: tuple[bytes, ...] = ()
    previous_action: Action | None = None
    # No target pose, achieved depth, contact truth, or simulator ground truth.

    def __post_init__(self):
        if self.mode is Mode.AUDIO and self.images:
            raise ValueError("Image leakage into audio-only observation")


@dataclass(frozen=True)
class Decision:
    action: Action
    rationale: str
    confidence: str
    simulated: bool = True


@dataclass(frozen=True)
class Execution:
    accepted: bool
    status: str
    detail: str
    simulated: bool = True


class Agent(Protocol):
    def reset(self, mode: Mode) -> None: ...
    def decide(self, observation: Observation) -> Decision: ...


class RobotBackend(Protocol):
    simulated: bool
    def execute(self, action: Action) -> Execution: ...
    def stop(self) -> None: ...
    def verify(self) -> bool: ...
