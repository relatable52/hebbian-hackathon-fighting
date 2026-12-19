"""Exercise the single simulated SO-101 through the local RUA SDK."""

import asyncio

from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    ArmMode,
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
)


async def main() -> None:
    async with RuaClient(server="http://127.0.0.1:8792") as server:
        robot = await server.state()
        if robot.robot != "so101-mujoco" or len(robot.arms) != 1:
            raise SystemExit("Expected the local single-arm so101-mujoco profile.")
        arm = server.arm("arm")
        async with server.session(record=False):
            if (await arm.state()).mode != ArmMode.holding:
                result = await arm.enable()
                if not result.completed:
                    raise SystemExit(f"Enable failed: {result}")
            # The folded rest pose can obstruct the fingers. Use a raised
            # reference pose for both ends of the pan-and-grip test.
            home = [0.0, -0.45, 0.35, 0.5, 0.0]
            target = home.copy()
            target[0] = 0.2

            async def move(joints: list[float], grip: float, label: str) -> None:
                result = await arm.run_job(
                    [
                        JobMove(
                            goal=JobJointsGoal(joints=joints), max_joint_speed=0.25
                        ),
                        JobGripper(gripper_opening=grip),
                    ],
                    purpose=label,
                )
                if not isinstance(result.phase, JobRunCompleted):
                    raise SystemExit(f"{label} failed: {result.phase}")
                state = await arm.state()
                error = max(
                    abs(a - b)
                    for a, b in zip(state.measured_joints, joints, strict=True)
                )
                print(label, state.measured_joints, state.gripper_opening)
                if (
                    error > 0.05
                    or state.gripper_opening is None
                    or abs(state.gripper_opening - grip) > 0.1
                ):
                    raise SystemExit(f"{label}: feedback outside tolerance")

            await move(home, 0.2, "Raise arm")
            await move(target, 0.8, "Pan shoulder and open grip")
            await move(home, 0.2, "Return to reference pose")


if __name__ == "__main__":
    asyncio.run(main())
