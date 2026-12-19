"""Joint-space primitives shared by manipulation skills."""

import asyncio
import time

from hebbian_rua.client.contract.server_api import (
    ArmMode,
    JobGripper,
    JobJointsGoal,
    JobMove,
)

from .kinematics import Pose
from .observations import Observation, Observer
from .results import Result


def near(obs: Observation, pose: Pose, tolerance: float = 0.025) -> bool:
    joints = obs.arm.measured_joints
    return len(joints) == len(pose) and all(
        abs(q - goal) < tolerance for q, goal in zip(joints, pose, strict=True)
    )


def healthy(obs: Observation) -> None:
    state = obs.arm
    if (
        state.fault
        or state.mode != ArmMode.holding
        or state.active_trip
        or state.interlocks
    ):
        raise RuntimeError(
            f"Arm unavailable: {state.mode}, {state.fault or state.active_trip or state.interlocks}"
        )


class Motion:
    def __init__(self, observer: Observer):
        self.observe = observer
        self.arm = observer.arm

    async def execute(
        self, name: str, steps: list[JobMove | JobGripper], target: Pose
    ) -> Result:
        before = await self.observe.read()
        healthy(before)
        job = await self.arm.start_job(
            steps, purpose=name, expected_revision=before.arm.revision
        )
        try:
            async with asyncio.timeout(30):
                run = await job.wait()
        except (TimeoutError, asyncio.CancelledError):
            await job.cancel()
            raise
        if run.phase.state != "completed":
            raise RuntimeError(f"{name} failed: {run.phase}")
        obs = await self.observe.read(after=time.time() + 0.1)
        healthy(obs)
        if not near(obs, target):
            raise RuntimeError(f"{name}: measured joints outside tolerance")
        print(f"{name}: reached", flush=True)
        return Result(name, obs)

    async def move(self, name: str, target: Pose, speed: float = 0.25) -> Result:
        return await self.execute(name, [joint(target, speed)], target)

    async def gripper(self, name: str, opening: float, pose: Pose) -> Result:
        return await self.execute(name, [JobGripper(gripper_opening=opening)], pose)


def joint(target: Pose, speed: float) -> JobMove:
    return JobMove(goal=JobJointsGoal(joints=list(target)), max_joint_speed=speed)
