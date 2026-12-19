"""Join timestamped arm feedback and live simulator measurements."""

import asyncio
import time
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
    fixture: tuple[float, float, float]
    position_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    lower_yaw_deg: float
    turn: tuple[float, float]
    shift: float
    lower: float
    warnings: int
    unwanted: bool
    fixture_hit: bool
    supported: bool
    contacts: list[Contact]

    @property
    def relative_angle(self) -> float:
        lo, hi = self.turn
        if not 0 <= hi - lo <= 2 or max(abs(lo), abs(hi)) > 93:
            raise RuntimeError(
                "Top pieces disagree or are outside the supported quarter-turn range"
            )
        return (lo + hi) / 2

    @property
    def body_grasp(self) -> bool:
        # The stationary jaw reaches below the seam, the hinged one touches
        # the opposite upper edge. Require actual load on both sides.
        return any(
            c.finger == "arm_fixed_finger" and "pZ" not in c.piece.split("_")
            for c in self.contacts
        ) and any(c.finger == "arm_moving_finger" for c in self.contacts)

    @property
    def top_grasp(self) -> bool:
        return {c.finger for c in self.contacts if "pZ" in c.piece.split("_")} >= {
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
