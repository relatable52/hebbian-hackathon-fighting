"""Roll the cube onto the table and return it red face up to the fixture."""

import math
import time
from itertools import pairwise

import numpy as np
from hebbian_rua.client.contract.server_api import JobJointsGoal, JobMove, JobWaypoint

from .flex import face_error
from .motion import healthy


def prepare(axis, high):
    """Check the corrected arm waypoints in a private MuJoCo model."""
    if axis != "x":
        raise RuntimeError("Table placement uses the X grasp")
    from table_reach import table_plan

    search, mid, q, _, _, path = table_plan(bearing_deg=24)
    s = search.s
    mid[:5] = high
    mid[3] -= 0.80
    # Compensate for the cube rolling in the taped fingers under load.
    for w in [q, *path]:
        w[1:4] += [0.10, 0.12, -0.285]
    # Gradually reduce elbow flex as the tool clears the resting cube.
    for i, w in enumerate(path):
        w[2] -= 0.12 * i / (len(path) - 1)
    obstacles = set(s.holder) | {search.table}
    waypoints = [np.r_[high, mid[-1]], mid, q, path[0], path[len(path) // 2], path[-1]]
    for start, end in pairwise(waypoints):
        for w in np.linspace(start, end, 25):
            if np.any(w < s.limits[:, 0]) or np.any(w > s.limits[:, 1]):
                raise RuntimeError("Table path outside joint limits")
            s.set_arm(w)
            for a, b in s.d.contact.geom:
                if (a in s.robot and b in obstacles) or (
                    b in s.robot and a in obstacles
                ):
                    raise RuntimeError("Table path intersects table or fixture")
    return mid, q, path[len(path) // 2], path[-1]


def move(path, speed):
    return JobMove(
        goal=JobJointsGoal(joints=list(path[-1][:5])),
        max_joint_speed=speed,
        waypoints=[
            JobWaypoint(at=JobJointsGoal(joints=list(q[:5]))) for q in path[:-1]
        ],
    )


def report(c):
    center = tuple(round(x * 1000, 1) for x in c.position_m)
    print(
        f"Center {center} mm, +X error {face_error(c.quaternion_wxyz, 0):.2f}°, "
        f"heading {math.degrees(heading(c)):.2f}°, pieces {c.piece_error_deg:.2f}°, on table {c.on_table}, "
        f"finger contacts {len(c.contacts)}, fixture hit {c.fixture_hit}",
        flush=True,
    )


async def place(motion, route, baseline):
    mid, q, pull, end = route
    c = (
        await motion.execute("Carry to table", [move([mid, q], 1.1)], tuple(q[:5]))
    ).observation.cube
    report(c)
    if (
        c.table_contact_steps != baseline
        or c.fixture_hit
        or c.warnings
        or math.dist(c.position_m, (0.275, 0.086, 0.036)) > 0.025
        or c.supported
        or not c.on_table
        or face_error(c.quaternion_wxyz, 0) > 35
    ):
        raise RuntimeError("Table placement missed")
    await motion.gripper("Release", 0.95 / 1.5, tuple(q[:5]))
    result = await motion.execute("Withdraw", [move([pull, end], 0.45)], tuple(end[:5]))
    start = result.observation.cube.simulation_seconds
    stable_since = None
    while True:
        obs = await motion.observe.read(after=time.time() + 0.25)
        healthy(obs)
        c = obs.cube
        t = c.simulation_seconds
        verify_support(c, baseline)
        if aligned(c):
            if stable_since is None:
                stable_since = t
            if t - stable_since >= 0.5:
                break
        else:
            stable_since = None
        if t - start >= 25:
            report(c)
            raise RuntimeError("Cube did not settle within 25 simulation seconds")
    report(c)
    verify_table(c, baseline, (0.256, 0.088))
    print("PASS: +X up on table", flush=True)
    await restore(motion, c, baseline, end)


def verify_support(c, baseline):
    if (
        c.contacts
        or not c.on_table
        or c.supported
        or c.table_contact_steps != baseline
        or c.fixture_hit
        or c.warnings
    ):
        raise RuntimeError("Unexpected contact or lost table support after withdrawal")


def aligned(c):
    return (
        c.piece_error_deg is not None
        and c.piece_error_deg <= 3
        and face_error(c.quaternion_wxyz, 0) <= 3
        and abs(c.position_m[2] - 0.0285) <= 0.001
    )


def verify_table(c, baseline, goal):
    """Reject a tipped, displaced or still held cube after withdrawal."""
    verify_support(c, baseline)
    if not aligned(c) or math.dist(c.position_m[:2], goal) > 0.025:
        raise RuntimeError("Table placement failed")


def heading(c):
    w, x, y, z = c.quaternion_wxyz
    return math.atan2(2 * (w * x - y * z), -2 * (x * z + w * y))


def pickup_plan(c, end):
    """Align with the measured -Z direction of the red-up cube."""
    from reach import rotate
    from table_reach import Search, pitch, yaw

    from .kinematics import GraspPlan

    search = Search()
    s = search.s
    angle = heading(c)
    center = np.array(c.position_m)
    pose = center, yaw(angle) @ pitch(-math.pi / 2)

    def target(height, extra, opening):
        # Add a 2.5 mm lateral pickup bias to reduce tilt under load.
        xy = center[:2] + rotate(angle) @ [-search.offset - extra, -0.0009 + 0.0025]
        q = s.ik(xy, height, angle, opening)
        if np.any(q < s.limits[:, 0]) or np.any(q > s.limits[:, 1]):
            raise RuntimeError("Table pickup outside joint limits")
        return q

    # The tabletop is 2 mm lower than the fixture floor. Leave 3 mm
    # clearance at the fixed finger until both jaws straddle the cube.
    hover = target(0.165, 0.003, 0.95)
    aligned = target(0.136, 0.003, 0.95)
    closed = target(0.136, 0, search.grip)
    lifted = target(0.162, -0.002, search.grip)
    for start, stop in [(end, hover), (hover, aligned)]:
        if not all(search.clear(q, pose) for q in np.linspace(start, stop, 75)):
            raise RuntimeError("Obstructed table pickup path")
    plan = GraspPlan(
        tuple(hover[:5]),
        tuple(aligned[:5]),
        tuple(closed[:5]),
        0.60,
        (search.grip - 0.04) / 1.5,
    )
    return plan, tuple(lifted[:5])


def check_return(result, baseline, held=False):
    c = result.observation.cube
    report(c)
    if c.fixture_hit or c.warnings or c.table_contact_steps != baseline:
        raise RuntimeError("Unexpected arm contact or simulation warning during return")
    if held and {i.finger for i in c.contacts} != {
        "arm_fixed_finger",
        "arm_moving_finger",
    }:
        raise RuntimeError("Lost two-finger contact during return")
    return c


async def restore(motion, c, baseline, end):
    from .grasp import Grasp
    from .kinematics import release_pose, whole_cube

    plan, lifted = pickup_plan(c, end)
    back, high = whole_cube("x", 0.040)
    g = Grasp(motion, plan)
    result = await motion.move("Above table", plan.approach, 0.65)
    verify_table(check_return(result, baseline), baseline, (0.256, 0.088))
    check_return(await g.align(), baseline)
    check_return(await g.grip(), baseline, True)
    c = check_return(await motion.move("Lift off table", lifted, 0.19), baseline, True)
    if c.on_table or c.position_m[2] < 0.045:
        raise RuntimeError("Table lift failed")
    c = check_return(await motion.move("Over fixture", high, 0.45), baseline, True)
    check_above_fixture(c)
    # Compensate for pitch and slip measured during the loaded table pickup.
    high = release_pose(high, c.position_m, correction=(0.00025, 0, 0.002, -0.05, 0))
    c = check_return(await motion.move("Level", high, 0.3), baseline, True)
    check_above_fixture(c)
    await motion.gripper("Reseat", back.opening, high)
    check_return(await motion.move("Free fixed finger", back.approach, 0.20), baseline)
    obs = await motion.observe.read(after=time.time() + 1.5)
    healthy(obs)
    report(obs.cube)
    verify_fixture(obs.cube)
    final = (await Grasp(motion, back).return_home()).observation.cube
    report(final)
    verify_fixture(final)
    print("PASS: +X up in fixture, arm home", flush=True)


def check_above_fixture(c):
    if (
        math.dist(c.position_m[:2], c.fixture[:2]) > 0.008
        or c.rim_clearance_mm <= 0
        or abs(math.degrees(heading(c))) > 8
        or face_error(c.quaternion_wxyz, 0) > 8
    ):
        raise RuntimeError("Cube outside fixture release window")


def verify_fixture(c):
    """Check orientation in the new frame. The original top now faces sideways."""
    if (
        c.contacts
        or not c.supported
        or c.on_table
        or c.fixture_hit
        or c.warnings
        or math.dist(c.position_m, (*c.fixture[:2], 0.0305)) > 0.002
        or face_error(c.quaternion_wxyz, 0) > 3
        or abs(math.degrees(heading(c))) > 3
        or c.piece_error_deg is None
        or c.piece_error_deg > 3
    ):
        raise RuntimeError("Rotated cube did not seat squarely in the fixture")
