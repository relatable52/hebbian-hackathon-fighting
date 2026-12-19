"""Run a positive quarter-turn against the local RUA simulator."""

import argparse
import asyncio
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    ArmMode,
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
    JobWaypoint,
)
from reach import Study


def move(*poses: Sequence[float] | np.ndarray, speed: float = 0.25) -> JobMove:
    goals = [JobJointsGoal(joints=list(q[:5])) for q in poses]
    return JobMove(
        goal=goals[-1],
        waypoints=[JobWaypoint(at=g) for g in goals[:-1]],
        max_joint_speed=speed,
    )


def plan() -> list[tuple[str, list[JobMove | JobGripper]]]:
    s = Study()
    if not np.allclose(s.center, [0.22, 0]) or abs(s.center_yaw) > 1e-6:
        raise SystemExit("This path requires the default fixture at (0.22, 0), yaw 0.")
    s.check(1)
    z = 0.150
    off, grip = s.fit(z)

    def at(deg: float = 0, height: float = 0, extra: float = 0) -> np.ndarray:
        return s.place(z + height, off + extra, grip, s.center_yaw + np.radians(deg))

    # Unfold to the side so the fingers clear the near edge of the cube.
    folded = [0.8, -1.74, 1.57, 1.29, -1.55]
    raised = [0.8, -0.45, 0.35, 0.5, 0.0]
    home = [0.0, -0.45, 0.35, 0.5, 0.0]
    return [
        ("Swing clear", [move(folded, speed=0.36)]),
        ("Raise", [move(raised, speed=0.55), move(home, speed=0.55)]),
        (
            "Approach",
            [JobGripper(gripper_opening=0.55), move(at(height=0.025, extra=0.003))],
        ),
        ("Lower", [move(at(extra=0.003), speed=0.2)]),
        (
            "Grip",
            [move(at(), speed=0.12), JobGripper(gripper_opening=(grip - 0.04) / 1.5)],
        ),
        ("Turn", [move(*(at(a) for a in range(10, 91, 10)), speed=0.32)]),
        (
            "Release",
            [JobGripper(gripper_opening=0.55), move(at(90, extra=0.003), speed=0.12)],
        ),
        ("Retract", [move(at(90, height=0.025, extra=0.003), speed=0.2)]),
        ("Clear cube", [move(home, speed=0.45), JobGripper(gripper_opening=0.03)]),
        ("Fold to side", [move(raised, speed=0.55), move(folded, speed=0.45)]),
        ("Return", [move([0.0, *folded[1:]], speed=0.36)]),
    ]


async def main(directory: Path, port: int) -> None:
    def feedback() -> dict:
        try:
            sample = json.loads((directory / "cube-state.json").read_text())
        except FileNotFoundError as error:
            raise SystemExit("Start just server and just sim first.") from error
        if not np.allclose(sample["fixture"], [0.22, 0, 0], atol=1e-5):
            raise SystemExit("Restart simulation with the default fixture.")
        if abs(time.time() - sample["timestamp"]) > 1:
            raise SystemExit("Stale simulation feedback")
        return sample

    phases = plan()
    async with RuaClient(server=f"http://127.0.0.1:{port}") as server:
        robot = await server.state()
        if robot.robot != "so101-mujoco" or len(robot.arms) != 1:
            raise SystemExit("Expected the local SO-101 MuJoCo profile")
        if max(map(abs, feedback()["turn"])) > 2:
            raise SystemExit("Start with a fresh solved cube")
        arm = server.arm("arm")
        if (
            max(
                abs(
                    np.array(robot.arms[0].measured_joints)
                    - [0, -1.74, 1.57, 1.29, -1.55]
                )
            )
            > 0.14
        ):
            raise SystemExit("Expected a folded arm. Restart the simulator and server.")
        async with server.session(record=False):
            if (await arm.state()).mode != ArmMode.holding:
                result = await arm.enable()
                if not result.completed:
                    raise SystemExit(f"Enable failed: {result}")
            for label, steps in phases:
                result = await arm.run_job(steps, purpose=label)
                if not isinstance(result.phase, JobRunCompleted):
                    raise SystemExit(f"{label} failed: {result.phase}")
                await asyncio.sleep(0.25)
                state = await arm.state()
                sample = feedback()
                print(label, np.round(sample["turn"], 2), "degrees", flush=True)
                if (
                    state.mode != ArmMode.holding
                    or sample["shift"] >= 2
                    or sample["lower"] >= 3
                    or sample["unwanted"]
                    or sample["warnings"]
                ):
                    raise SystemExit(f"{label}: {state.mode} {sample}")
            await asyncio.sleep(0.8)
            final = feedback()
            if (
                max(abs(t - 90) for t in final["turn"]) > 5
                or final["lower"] >= 3
                or final["shift"] >= 2
                or final["warnings"]
                or final["unwanted"]
                or not {"arm_fixed_finger", "arm_moving_finger"}.issubset(
                    final["touched"]
                )
            ):
                raise SystemExit(f"Turn outside tolerance: {final}")
            print("PASS", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=8792)
    args = parser.parse_args()
    asyncio.run(main(args.directory, args.port))
