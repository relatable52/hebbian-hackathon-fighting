"""Provider-neutral contracts. No robot addresses or model credentials."""
from __future__ import annotations

import math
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
    MOVE = "move_cartesian"
    OPEN_GRIPPER = "open_gripper"
    CLOSE_GRIPPER = "close_gripper"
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


def _finite_triplet(values: object, name: str) -> tuple[float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError(f"{name} must contain exactly three numbers")
    if any(type(v) not in (int, float) for v in values):
        raise ValueError(f"{name} must contain only numbers")
    try:
        result = tuple(float(v) for v in values)
    except OverflowError as error:
        raise ValueError(f"{name} must contain finite numbers") from error
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"{name} must contain finite numbers")
    return result


@dataclass(frozen=True)
class CartesianTarget:
    """Proposed gripper_frame_link pose in the SO-101 base frame.

    XYZ is absolute in metres. Optional fixed-axis roll, pitch, yaw in degrees
    follows Rz(yaw) @ Ry(pitch) @ Rx(roll), matching Amit's Cartesian interface.
    """

    frame: str
    xyz_m: tuple[float, float, float]
    rpy_deg: tuple[float, float, float] | None = None

    def __post_init__(self):
        if self.frame != "base_link":
            raise ValueError("Cartesian target frame must be base_link")
        object.__setattr__(self, "xyz_m", _finite_triplet(self.xyz_m, "xyz_m"))
        if self.rpy_deg is not None:
            object.__setattr__(self, "rpy_deg", _finite_triplet(self.rpy_deg, "rpy_deg"))

    def describe(self) -> str:
        xyz = ", ".join(f"{v:g}" for v in self.xyz_m)
        text = f"{self.frame} XYZ (m): [{xyz}]"
        if self.rpy_deg is not None:
            rpy = ", ".join(f"{v:g}" for v in self.rpy_deg)
            text += f"; RPY (deg): [{rpy}]"
        return text


@dataclass(frozen=True)
class Decision:
    action: Action
    rationale: str
    confidence: str
    simulated: bool = True
    target: CartesianTarget | None = None

    def __post_init__(self):
        if not isinstance(self.action, Action):
            raise ValueError("Unknown action")
        if self.action is Action.MOVE:
            if not isinstance(self.target, CartesianTarget):
                raise ValueError("move_cartesian requires a Cartesian target")
        elif self.target is not None:
            raise ValueError("Only move_cartesian accepts a Cartesian target")

    @classmethod
    def from_payload(cls, payload: object, *, simulated: bool) -> Decision:
        """Validate model output. The caller owns the execution mode."""
        if not isinstance(payload, dict):
            raise ValueError("Expected a decision JSON object")
        required = {"action", "rationale", "confidence"}
        if not required <= payload.keys() or payload.keys() - required - {"target"}:
            raise ValueError("Expected action, rationale, confidence, and optional target")
        if not isinstance(payload["action"], str):
            raise ValueError("action must be a string")
        action = Action(payload["action"])
        rationale, confidence = payload["rationale"], payload["confidence"]
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("rationale must be a nonempty string")
        if confidence not in ("low", "medium", "high"):
            raise ValueError("confidence must be low, medium, or high")
        target = None
        raw_target = payload.get("target")
        if raw_target is not None:
            if (not isinstance(raw_target, dict) or not {"frame", "xyz_m"} <= raw_target.keys()
                    or raw_target.keys() - {"frame", "xyz_m", "rpy_deg"}):
                raise ValueError("target requires frame, xyz_m, and optional rpy_deg")
            target = CartesianTarget(**raw_target)
        return cls(action, rationale, confidence, simulated=simulated, target=target)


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
    def execute(self, action: Action, target: CartesianTarget | None = None) -> Execution: ...
    def stop(self) -> None: ...
    def verify(self) -> bool: ...
