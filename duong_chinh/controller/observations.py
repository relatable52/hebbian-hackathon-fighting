"""Join timestamped arm feedback and live simulator measurements."""

import asyncio
import math
import time
import uuid
from pathlib import Path

from hebbian_rua.client.contract.server_api import ArmState
from hebbian_rua.client.rua_client import Arm
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Contact(BaseModel):
    finger: str
    piece: str
    normal_newtons: float = Field(gt=0)


class CubeState(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    timestamp: float
    simulation_seconds: float
    skill_id: str | None = None
    on_table: bool | None = None
    table_contact_steps: int | None = None
    piece_error_deg: float | None = None
    center_in_finger_mm: tuple[float, float, float] | None = None
    finger_friction: dict[str, float] = Field(default_factory=dict)
    rim_clearance_mm: float | None = None
    fixture: tuple[float, float, float]
    position_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    lower_yaw_deg: float
    turn: tuple[float, float] | None
    top_face: str | None = None
    top_pieces: list[str] | None = None
    shift: float
    lower: float
    warnings: int
    unwanted: bool
    touched: list[str] = Field(default_factory=list)
    fixture_hit: bool
    supported: bool
    contacts: list[Contact]

    @property
    def relative_angle(self) -> float:
        if self.turn is None:
            raise RuntimeError("Cube has no unambiguous top layer")
        lo, hi = self.turn
        if not 0 <= hi - lo <= 2:
            raise RuntimeError("Top pieces disagree")
        return (lo + hi) / 2

    @property
    def alignment_error_deg(self) -> float:
        """Distance of the top layer from a single aligned quarter-turn."""
        if self.turn is None:
            return math.inf
        lo, hi = self.turn
        center = (lo + hi) / 2
        nearest = round(center / 90) * 90
        return max(abs(lo - nearest), abs(hi - nearest))

    def is_top(self, piece: str) -> bool:
        if self.top_pieces is None:  # Older simulator snapshots
            return "pZ" in piece.split("_")
        return piece in self.top_pieces

    @property
    def body_grasp(self) -> bool:
        return self.turn is not None and self.holds_body(self.contacts)

    def holds_body(self, contacts: list[Contact]) -> bool:
        # The stationary jaw reaches below the seam, the hinged one touches
        # the opposite upper edge. Require actual load on both sides.
        return any(
            c.finger == "arm_fixed_finger" and not self.is_top(c.piece)
            for c in contacts
        ) and any(c.finger == "arm_moving_finger" for c in contacts)

    @property
    def top_grasp(self) -> bool:
        return {c.finger for c in self.contacts if self.is_top(c.piece)} >= {
            "arm_fixed_finger",
            "arm_moving_finger",
        }


class Observation(BaseModel):
    arm: ArmState
    cube: CubeState

    def summary(self) -> dict:
        return {
            "arm": self.arm.model_dump(
                mode="json",
                include={
                    "mode": True,
                    "fault": True,
                    "measured_joints": True,
                    "measured_joint_velocities": True,
                    "measured_joint_efforts": True,
                    "gripper_opening": True,
                    "sampled_unix_nano": True,
                    "tool": {"position", "quaternion"},
                },
            ),
            "cube": self.cube.model_dump(),
            "both_fingers_on_top": self.cube.top_grasp,
        }


class Observer:
    def __init__(self, arm: Arm, directory: Path):
        self.arm = arm
        self.path = directory / "cube-state.json"
        self.skill_id: str | None = None

    async def begin_skill(self) -> Observation:
        """Request a new measurement baseline without changing physics."""
        token = uuid.uuid4().hex
        request = self.path.with_name("skill-request")
        tmp = request.with_suffix("." + token)
        tmp.write_text(token)
        tmp.replace(request)
        self.skill_id = None
        async with asyncio.timeout(4):
            while True:
                obs = await self.read()
                if obs.cube.skill_id is None:
                    raise RuntimeError("Restart the simulator for per-skill feedback")
                if obs.cube.skill_id == token:
                    self.skill_id = token
                    return obs
                await asyncio.sleep(0.025)

    async def read(self, after: float = 0) -> Observation:
        """Wait for both sources to advance past a phase boundary."""
        async with asyncio.timeout(3):
            while True:
                state = await self.arm.state()
                try:
                    cube = CubeState.model_validate_json(self.path.read_bytes())
                except (FileNotFoundError, ValidationError) as error:
                    raise RuntimeError(
                        "Missing or incompatible feedback. Restart just sim."
                    ) from error
                if self.skill_id is not None and cube.skill_id != self.skill_id:
                    raise RuntimeError(
                        "Simulator feedback baseline changed during skill"
                    )
                stamp = state.sampled_unix_nano
                if stamp is not None:
                    robot_time = int(stamp.root) / 1e9
                    now = time.time()
                    if (
                        min(robot_time, cube.timestamp) > after
                        and abs(now - robot_time) < 0.5
                        and abs(now - cube.timestamp) < 0.5
                        and abs(robot_time - cube.timestamp) < 0.25
                    ):
                        return Observation(arm=state, cube=cube)
                await asyncio.sleep(0.025)
