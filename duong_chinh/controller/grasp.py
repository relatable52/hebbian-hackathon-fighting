"""Shared approach, alignment, grip and withdrawal phases."""

import time

from hebbian_rua.client.contract.server_api import ArmMode, JobGripper

from .kinematics import HOME, RAISED, REST, SIDE, GraspPlan
from .motion import Motion, healthy, joint, near
from .observations import Observation
from .results import Result


class Grasp:
    def __init__(self, motion: Motion, plan: GraspPlan):
        self.motion = motion
        self.plan = plan

    async def approach(self) -> Result:
        m = self.motion
        obs = await m.observe.read()
        if not near(obs, REST, 0.14):
            raise RuntimeError("Approach requires a folded arm")
        if obs.arm.mode == ArmMode.disabled:
            result = await m.arm.enable()
            if not result.completed:
                raise RuntimeError(f"Enable failed: {result}")
            healthy(await m.observe.read(after=time.time()))
        # Rising directly from rest sweeps the jaw into the fixture.
        await m.move("Swing clear", SIDE, 0.36)
        await m.execute("Raise", [joint(RAISED, 0.55), joint(HOME, 0.55)], HOME)
        return await m.execute(
            "Approach",
            [
                JobGripper(gripper_opening=self.plan.opening),
                joint(self.plan.approach, 0.25),
            ],
            self.plan.approach,
        )

    async def align(self) -> Result:
        obs = await self.motion.observe.read()
        if (
            not near(obs, self.plan.approach)
            or (obs.arm.gripper_opening or 0) < self.plan.opening - 0.03
        ):
            raise RuntimeError("Alignment requires open fingers above the cube")
        return await self.motion.move("Align", self.plan.aligned, 0.2)

    async def grip(self) -> Result:
        obs = await self.motion.observe.read()
        if (
            not near(obs, self.plan.aligned)
            or (obs.arm.gripper_opening or 0) < self.plan.opening - 0.03
        ):
            raise RuntimeError("Expected open fingers at the aligned pose")
        return await self.motion.execute(
            "Grip",
            [
                joint(self.plan.grasp, 0.12),
                JobGripper(gripper_opening=self.plan.closing),
            ],
            self.plan.grasp,
        )

    async def release(self) -> Result:
        obs = await self.motion.observe.read()
        if not (near(obs, self.plan.grasp) or near(obs, self.plan.aligned)):
            raise RuntimeError("Release requires a supported grasp or alignment pose")
        opened = await self.motion.gripper(
            "Open", self.plan.opening, tuple(obs.arm.measured_joints)
        )
        if (opened.observation.arm.gripper_opening or 0) < self.plan.opening - 0.03:
            raise RuntimeError("Gripper did not open")
        return await self.motion.move("Clear fingers", self.plan.aligned, 0.12)

    async def retract(self) -> Result:
        obs = await self.motion.observe.read()
        if (
            not near(obs, self.plan.aligned)
            or obs.cube.contacts
            or (obs.arm.gripper_opening or 0) < self.plan.opening - 0.03
        ):
            raise RuntimeError("Cannot retract until the fingers are clear")
        return await self.motion.move("Retract", self.plan.approach, 0.2)

    async def return_home(self) -> Result:
        m = self.motion
        if not near(await m.observe.read(), self.plan.approach):
            raise RuntimeError("Return requires the approach pose")
        await m.execute(
            "Clear cube", [joint(HOME, 0.45), JobGripper(gripper_opening=0.03)], HOME
        )
        await m.execute("Fold to side", [joint(RAISED, 0.55), joint(SIDE, 0.45)], SIDE)
        return await m.move("Return", REST, 0.36)


def check_cube(obs: Observation, start_angle: float) -> None:
    cube = obs.cube
    if (
        cube.warnings
        or cube.unwanted
        or cube.lower >= 3
        or cube.shift >= 2
        or cube.turn is None
        or max(abs(t - start_angle) for t in cube.turn) > 2
    ):
        raise RuntimeError(f"Cube outside no-turn limits: {cube}")


async def verify_top(motion: Motion, start_angle: float) -> Result:
    for _ in range(3):
        obs = await motion.observe.read(after=time.time())
        healthy(obs)
        check_cube(obs, start_angle)
        if not obs.cube.top_grasp:
            raise RuntimeError(
                f"Top grasp unconfirmed: {obs.cube.contacts}. Use just release."
            )
    return Result("Grasp verified", obs)
