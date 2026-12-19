"""Absolute top-layer targets with one bounded endpoint correction."""

import math

from hebbian_rua.client.contract.server_api import JobWaypoint

from .grasp import Grasp, check_cube
from .kinematics import top_layer
from .motion import Motion, joint
from .observations import Observation


def remaining(obs: Observation, target: float) -> float:
    start = obs.cube.relative_angle
    if not -90 <= target <= 90 or abs(target - start) > 90.5:
        raise RuntimeError(
            "Choose an absolute target in [-90, 90] within one quarter-turn"
        )
    return target - start


async def turn(motion: Motion, obs: Observation, target: float) -> Grasp:
    yaw = obs.cube.relative_angle + obs.cube.lower_yaw_deg
    for attempt in range(2):
        error = remaining(obs, target)
        if max(abs(t - target) for t in obs.cube.turn) <= 5:
            break
        if not obs.cube.top_grasp or (attempt and abs(error) > 12):
            raise RuntimeError("Lost grasp or correction exceeds 12 degrees")
        print(
            f"Measured {obs.cube.relative_angle:.2f}°, remaining {error:+.2f}°",
            flush=True,
        )
        count = math.ceil(abs(error) / 10)
        plans = [top_layer(yaw + error * i / count) for i in range(1, count + 1)]
        goal = plans[-1].grasp
        step = joint(goal, 0.16 if attempt else 0.32)
        step.waypoints.extend(
            JobWaypoint(at=joint(p.grasp, 0.32).goal) for p in plans[:-1]
        )
        obs = (
            await motion.execute("Correct" if attempt else "Turn", [step], goal)
        ).observation
        check_cube(obs, obs.cube.relative_angle)
        yaw += error
    return Grasp(motion, top_layer(yaw))
