"""Verify a grasp spanning the cube body with an optional lift test."""

import math
import time

from hebbian_rua.client.contract.server_api import JobJointsGoal, JobMove, JobWaypoint

from .grasp import Grasp
from .kinematics import REST, release_pose, spin_path, whole_cube
from .motion import Motion, healthy, near
from .observations import Observation


def seated(obs: Observation, target: float = 0) -> None:
    cube = obs.cube
    if (
        cube.warnings
        or cube.fixture_hit
        or not cube.supported
        or (abs(cube.lower_yaw_deg - target) if target else cube.lower) >= 3
        or cube.alignment_error_deg > 2
    ):
        raise RuntimeError(f"Expected a seated aligned cube: {cube}")


def verify_reseat(obs: Observation, target: float = 0) -> None:
    cube = obs.cube
    distance = math.dist(cube.position_m, (*cube.fixture[:2], 0.0305))
    if distance > 0.002 or cube.contacts:
        raise RuntimeError(
            f"Reseat failed: center error {distance * 1000:.1f} mm, "
            f"{len(cube.contacts)} finger contacts. Restart the simulation."
        )
    # A prior roll can leave any face up. Project the measured face normal
    # onto world Z instead of assuming the original +Z face is still on top.
    w, x, y, z = cube.quaternion_wxyz
    up = (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
    face = cube.top_face or "+Z"
    vertical = up["XYZ".index(face[1])] * (1 if face[0] == "+" else -1)
    tilt = math.degrees(math.acos(max(-1, min(1, vertical))))
    if tilt > 2 or (cube.piece_error_deg is not None and cube.piece_error_deg > 2):
        raise RuntimeError(
            f"Reseat failed: tilt {tilt:.2f}°, piece error {cube.piece_error_deg}°"
        )
    seated(obs, target)


async def body_cycle(motion: Motion, action: str, axis: str = "x") -> None:
    table = action == "place-table"
    flex = action in {"flex-body", "spin-flex"}
    spin = action in {"spin-body", "spin-flex"}
    target = (-90 if axis == "y" else 90) if spin else 0
    plan, lift = whole_cube(axis)
    high = (
        whole_cube(axis, 0.040)[1]
        if flex or table or action in {"lift-body", "drop-body", "spin-body"}
        else None
    )
    if table:
        from .table import place, prepare

        route = prepare(axis, high)
    grasp = Grasp(motion, plan)
    obs = await motion.observe.read()
    if table and None in (
        obs.cube.on_table,
        obs.cube.table_contact_steps,
        obs.cube.piece_error_deg,
    ):
        raise RuntimeError("Restart just sim-tape for table measurements.")
    if table and any(
        obs.cube.finger_friction.get(finger) != 2.0
        for finger in ("arm_fixed_finger", "arm_moving_finger")
    ):
        raise RuntimeError(
            "Table placement is calibrated for just sim-tape at friction 2."
        )
    if flex and obs.cube.center_in_finger_mm is None:
        raise RuntimeError("Restart just sim for 3D measurements")
    if high is not None and obs.cube.rim_clearance_mm is None:
        raise RuntimeError("Restart just sim for fixture rim measurements.")
    if action != "release-body":
        seated(obs)
        if near(obs, REST, 0.14):
            seated((await grasp.approach()).observation)
        if near(await motion.observe.read(), plan.approach):
            seated((await grasp.align()).observation)
        if not (await motion.observe.read()).cube.body_grasp:
            await grasp.grip()
        for _ in range(3):
            obs = await motion.observe.read(after=time.time())
            healthy(obs)
            seated(obs)
            if not near(obs, plan.grasp):
                raise RuntimeError("Body grasp unconfirmed. Check the selected axis.")
            if not obs.cube.body_grasp:
                raise RuntimeError(
                    f"Body grasp unconfirmed: {obs.cube.contacts}. Use just release-body {axis}"
                )
        print("Body contact verified across three samples", flush=True)
        if action == "grasp-body":
            return
        initial = obs.cube.position_m[2]
        await motion.move("Test lift", lift, 0.11)
        passed = True
        for _ in range(5):
            obs = await motion.observe.read(after=time.time())
            healthy(obs)
            c = obs.cube
            rise = (c.position_m[2] - initial) * 1000
            print(
                f"Rise {rise:.2f} mm; fixture contact {c.supported}; body grasp {c.body_grasp}; yaw {c.lower:.2f}; xy ({c.position_m[0] * 1000:.2f}, {c.position_m[1] * 1000:.2f})",
                flush=True,
            )
            passed &= (
                rise >= 2
                and not c.supported
                and c.body_grasp
                and not c.fixture_hit
                and not c.warnings
                and c.lower < 3
                and c.alignment_error_deg < 2
            )
        if high is not None and passed:
            obs = (await motion.move("Full lift", high, 0.22)).observation
            start = obs.cube.simulation_seconds
            while True:
                healthy(obs)
                c = obs.cube
                elapsed = c.simulation_seconds - start
                rise = (c.position_m[2] - initial) * 1000
                print(
                    f"{elapsed:.2f}s rise {rise:.2f} mm, rim clearance {c.rim_clearance_mm:.2f} mm, grasp {c.body_grasp}, yaw {c.lower:.2f}",
                    flush=True,
                )
                passed = (
                    c.rim_clearance_mm > 0
                    and not c.supported
                    and c.body_grasp
                    and not c.fixture_hit
                    and not c.warnings
                    and c.lower < 3
                    and c.alignment_error_deg < 2
                )
                if spin or flex or table or not passed or elapsed >= 3:
                    break
                obs = await motion.observe.read(after=time.time())
            if table and passed:
                await place(motion, route, c.table_contact_steps)
                return
            if spin and passed:
                path = spin_path(axis, target - c.lower_yaw_deg)
                high = path[-1]
                move = JobMove(
                    goal=JobJointsGoal(joints=list(high)),
                    max_joint_speed=0.65,
                    waypoints=[
                        JobWaypoint(at=JobJointsGoal(joints=list(q))) for q in path[:-1]
                    ],
                )
                c = (await motion.execute("Spin", [move], high)).observation.cube
                print(
                    f"Spin yaw {c.lower_yaw_deg:.2f}, clearance {c.rim_clearance_mm:.2f}, turn {c.turn}, grasp {c.body_grasp}",
                    flush=True,
                )
                if (
                    abs(c.lower_yaw_deg - target) >= 3
                    or not c.body_grasp
                    or c.supported
                    or c.rim_clearance_mm <= 0
                    or c.fixture_hit
                    or c.warnings
                    or c.alignment_error_deg >= 2
                ):
                    raise RuntimeError("Spin unconfirmed. Restart simulation.")
            if flex and passed:
                from .flex import flex_trial

                await flex_trial(motion, high, c, target)
                return
            if action in {"drop-body", "spin-body"} and passed:
                if spin and axis == "y":
                    high = release_pose(high, c.position_m)
                    c = (await motion.move("Level", high, 0.24)).observation.cube
                    if c.warnings or c.fixture_hit or not (c.supported or c.body_grasp):
                        raise RuntimeError(
                            "Cube unsupported after correction. Restart simulation."
                        )
                    print(
                        f"Level: contact {c.body_grasp}, supported {c.supported}, yaw {c.lower_yaw_deg:.2f}",
                        flush=True,
                    )
                print(
                    f"Release pose: {c.position_m}, quaternion {c.quaternion_wxyz}",
                    flush=True,
                )
                await motion.gripper("Drop", plan.opening, high)
                released = await motion.observe.read(after=time.time() + 0.8)
                healthy(released)
                c = released.cube
                print(
                    f"Settled pose: {c.position_m}, quaternion {c.quaternion_wxyz}, yaw {c.lower_yaw_deg:.2f}, turn {c.turn}, contacts {len(c.contacts)}",
                    flush=True,
                )
                verify_reseat(released, target)
                if spin:
                    grasp = Grasp(motion, whole_cube("y" if axis == "x" else "x")[0])
                await motion.move("Clear fixture", grasp.plan.approach, 0.15)
                final = (await grasp.return_home()).observation
                verify_reseat(final, target)
                print(
                    f"PASS: seated after withdrawal, yaw {final.cube.lower_yaw_deg:.2f}°, center {final.cube.position_m}",
                    flush=True,
                )
                return
            await motion.move("Lower", lift, 0.22)
        await motion.move("Reseat", plan.grasp, 0.11)
    else:
        passed = True
    released = await grasp.release()
    if high is not None:
        verify_reseat(released.observation)
    await grasp.retract()
    final = await grasp.return_home()
    if high is not None:
        verify_reseat(final.observation)
    else:
        seated(final.observation)
    if not passed:
        raise RuntimeError(
            "Body lift verification failed. Cube reseated and arm folded. "
            "Check just observe before retrying."
        )
    print("PASS: released and seated", flush=True)
