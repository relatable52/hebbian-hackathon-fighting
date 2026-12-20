"""Absolute and relative top-layer turns with one bounded endpoint correction."""

import math

from hebbian_rua.client.contract.server_api import JobJointsGoal, JobMove, JobWaypoint

from .grasp import Grasp, check_cube
from .kinematics import top_layer
from .motion import Motion
from .observations import Observation


def quarter_target(start: float, action: str) -> int:
    """Snap to the next quarter-turn, viewed from above the cube."""
    aligned = round(start / 90) * 90
    if abs(start - aligned) > 5:
        raise RuntimeError("Relative turns require an aligned top layer")
    return aligned + {"turn-cw": -90, "turn-ccw": 90}[action]


def remaining(obs: Observation, target: float, *, relative=False) -> float:
    start = obs.cube.relative_angle
    if relative:
        if abs(target - start) > 96:
            raise RuntimeError(
                "Relative turn exceeds one quarter-turn plus alignment correction"
            )
        return target - start
    if not -90 <= target <= 90 or abs(target - start) > 90.5:
        raise RuntimeError(
            "Choose an absolute target in [-90, 90] within one quarter-turn"
        )
    return target - start


async def turn(
    motion: Motion, obs: Observation, target: float, *, relative=False, offset=0
) -> Grasp:
    yaw = obs.cube.relative_angle + obs.cube.lower_yaw_deg - offset
    for attempt in range(2):
        error = remaining(obs, target, relative=relative)
        if max(abs(t - target) for t in obs.cube.turn) <= 5:
            break
        if not obs.cube.top_grasp or (attempt and abs(error) > 12):
            raise RuntimeError("Lost grasp or correction exceeds 12 degrees")
        print(
            f"Measured {obs.cube.relative_angle:.2f}°, remaining {error:+.2f}°",
            flush=True,
        )
        # Taped trials finished about 1.6 degrees short. Compensate on
        # the first relative stroke and verify against the original target.
        if (
            relative
            and not attempt
            and all(
                obs.cube.finger_friction.get(finger) == 2
                for finger in ("arm_fixed_finger", "arm_moving_finger")
            )
        ):
            error += math.copysign(1.6, error)
        count = math.ceil(abs(error) / 10)
        plans = [top_layer(yaw + error * i / count) for i in range(1, count + 1)]
        goal = plans[-1].grasp
        step = JobMove(
            goal=JobJointsGoal(joints=list(goal)),
            max_joint_speed=0.16 if attempt else 0.32,
            waypoints=[
                JobWaypoint(at=JobJointsGoal(joints=list(p.grasp))) for p in plans[:-1]
            ],
        )
        obs = (
            await motion.execute("Correct" if attempt else "Turn", [step], goal)
        ).observation
        check_cube(obs, obs.cube.relative_angle)
        yaw += error
    return Grasp(motion, top_layer(yaw))
