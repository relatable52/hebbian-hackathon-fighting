#!/usr/bin/env python3
"""Move the simulated SO-101 tool to a pose relative to base_link."""

from __future__ import annotations

import argparse
import asyncio
import csv
import math
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

# Allow both ./cartesian.py and python3 cartesian.py from the workspace.
ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "rua/examples/mujoco_sim"
VENV = FIXTURE / ".venv"
if __name__ == "__main__" and Path(sys.prefix) != VENV:
    python = VENV / "bin/python"
    if not python.is_file():
        sys.exit("Run ./setup.sh to prepare the RUA simulator first.")
    os.execv(python, [str(python), "-u", __file__, *sys.argv[1:]])

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "rua"), str(FIXTURE)])
sys.path[:0] = [str(ROOT / "rua"), str(FIXTURE)]

import numpy as np
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    JobJointsGoal, JobMove, JobRunCompleted, JobWaypoint, PosePreviewCandidate,
    PreviewPose, PreviewRefused, ProjectedPoseOutcome, QuaternionOrientation,
)
from scene import build_scene, mujoco as mj
from settings import MujocoSettings
from simulate import camera, open_viewer, simulation

# Match the strict IK limits in rua/robot-geometry/src/ik.rs. These apply
# before motion, separately from the measured settling error.
IK_POSITION_M = 0.0005
IK_ANGLE_RAD = 0.005


class MotionError(RuntimeError):
    """An invalid pose, failed plan or missed target."""


def rotation(xyzw):
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, np.roll(xyzw, 1))
    return matrix.reshape(3, 3)


def quaternion(matrix):
    wxyz = np.empty(4)
    mj.mju_mat2Quat(wxyz, matrix.flatten())
    return np.roll(wxyz, -1)


def rpy_degrees(xyzw):
    """Decompose Rz(yaw) @ Ry(pitch) @ Rx(roll) with pitch in [-90°, 90°]."""
    matrix = rotation(xyzw)
    cos_pitch = math.hypot(matrix[0, 0], matrix[1, 0])
    pitch = math.atan2(-matrix[2, 0], cos_pitch)
    if cos_pitch < 1e-10:
        # At vertical pitch only the combined roll/yaw is observable.
        roll = 0.0
        yaw = math.atan2(-matrix[0, 1], matrix[1, 1])
    else:
        roll = math.atan2(matrix[2, 1], matrix[2, 2])
        yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    return np.rad2deg([roll, pitch, yaw])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    xyz = parser.add_mutually_exclusive_group(required=True)
    xyz.add_argument("--xyz", nargs=3, type=float, metavar=("X", "Y", "Z"),
                     help="Base-relative coordinates in metres")
    xyz.add_argument("--xyz-mm", nargs=3, type=float, metavar=("X", "Y", "Z"),
                     help="Base-relative coordinates in millimetres")
    ori = parser.add_mutually_exclusive_group()
    ori.add_argument("--rpy-deg", nargs=3, type=float, metavar=("ROLL", "PITCH", "YAW"),
                     help="Final tool orientation relative to base_link, in degrees. "
                          "Roll about fixed X, pitch about fixed Y, then yaw about fixed Z.")
    ori.add_argument("--quat", nargs=4, type=float, metavar=("X", "Y", "Z", "W"),
                     help="Tool orientation in the base frame, XYZW quaternion")
    parser.add_argument("--duration", type=float, default=2.5, help="Minimum move time in seconds")
    parser.add_argument("--direct", action="store_true", help="Use a joint-space path to the same Cartesian goal")
    parser.add_argument("--headless", action="store_true", help="Exit after verifying feedback, without a window")
    parser.add_argument("--csv", type=Path, help="Save the measured base-relative trajectory")
    args = parser.parse_args()
    args.position = np.array(args.xyz) if args.xyz else np.array(args.xyz_mm) / 1000
    if not np.all(np.isfinite(args.position)) or not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("Use finite XYZ coordinates and a positive, finite duration.")
    args.orientation = None
    if args.rpy_deg is not None:
        if not np.all(np.isfinite(args.rpy_deg)):
            parser.error("Roll, pitch and yaw must be finite.")
        wxyz = np.empty(4)
        mj.mju_euler2Quat(wxyz, np.deg2rad(args.rpy_deg), "XYZ")
        args.orientation = np.roll(wxyz, -1)
    elif args.quat is not None:
        norm = math.hypot(*args.quat)
        if not math.isfinite(norm) or norm == 0:
            parser.error("Supply a finite, nonzero quaternion in XYZW order.")
        args.orientation = np.array(args.quat) / norm
    return args


def angle_between(a, b):
    """Shortest rotation between unit quaternions, in radians."""
    return 2 * math.acos(min(1.0, abs(float(np.dot(a, b)))))


def pose_error(position, orientation, goal_position, goal_orientation):
    distance = 1000 * np.linalg.norm(position - goal_position)
    angle = None if goal_orientation is None else math.degrees(angle_between(orientation, goal_orientation))
    message = f"Position error {distance:.3f} mm"
    if angle is not None:
        message += f"   Orientation error {angle:.3f} deg"
    return message, distance <= 2.0 and (angle is None or angle <= 1.0)


async def preview(arm, position, orientation):
    target = PreviewPose(
        position=position.tolist(),
        orientation=None if orientation is None else QuaternionOrientation(quaternion=orientation.tolist()),
    )
    batch = await arm.preview_poses([PosePreviewCandidate(id=str(uuid4()), pose=target)])
    answer = batch.results[0].answer
    if isinstance(answer, PreviewRefused):
        raise MotionError(f"Pose refused by RUA. {answer.detail}")
    result = answer.projection.outcome
    if not isinstance(result, ProjectedPoseOutcome):
        raise MotionError(f"Pose unavailable. {result.reason}")
    return result


def corrected_orientation(pose, position, pan_origin):
    """Rotate the projected tool about the vertical shoulder axis toward the goal."""
    x, y = np.subtract(pose.position, pan_origin)[:2]
    tx, ty = (position - pan_origin)[:2]
    yaw = math.atan2(x * ty - y * tx, x * tx + y * ty)
    c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return quaternion(turn @ rotation(pose.quaternion))


async def solve_target(arm, position, orientation, pan_origin):
    result = await preview(arm, position, orientation)
    if result.within_tolerance:
        return result
    pose = result.pose
    # RUA exposes the cause as text. Only retry stalled IK, never a refusal,
    # joint limit, collision or other path constraint.
    if orientation is not None and (result.reason or "").startswith(
        "Not reachable exactly: the search stalled short of the pose"
    ):
        hint = corrected_orientation(pose, position, pan_origin)
        if angle_between(hint, orientation) < IK_ANGLE_RAD:
            retry = await preview(arm, position, hint)
            # RUA checked the hint. Independently check the ORIGINAL goal.
            distance = np.linalg.norm(position - retry.pose.position)
            angle = angle_between(retry.pose.quaternion, orientation)
            if retry.within_tolerance and distance < IK_POSITION_M and angle < IK_ANGLE_RAD:
                print(f"Refined IK preview against original target: {distance*1000:.3f} mm, "
                      f"{math.degrees(angle):.3f} deg.")
                return retry.model_copy(update={"pose": retry.pose.model_copy(update={
                    "position_error_meters": distance, "orientation_error_radians": angle,
                })})
    return result


def clear_joint_path(model, data, addresses, start, end, *, endpoint_only=False):
    """Sample the MuJoCo geometry, allowing the arm to leave existing resting contacts."""
    def penetrations(q):
        data.qpos[addresses] = q
        mj.mj_fwdPosition(model, data)
        depths = {}
        for contact in data.contact:
            if contact.dist < 0:
                pair = tuple(contact.geom)
                depths[pair] = max(depths.get(pair, 0), -contact.dist)
        return depths

    allowed = penetrations(start)
    steps = 1 if endpoint_only else max(1, math.ceil(np.max(np.abs(end - start)) / 0.025))
    for i in range(1, steps + 1):
        depths = penetrations(start + (end - start) * (i / steps))
        if any(depth > allowed.get(pair, 0) + 1e-6 for pair, depth in depths.items()):
            return False
        allowed = {pair: limit for pair, limit in allowed.items() if pair in depths}
    return True


async def check_simulated_projection(arm, model, data, config, state, result, position, orientation, direct):
    """Find a nearby RUA projection if MuJoCo geometry obstructs the first one."""
    start = np.array(state.measured_joints)
    addresses = [model.joint(f"arm_{name}").qposadr[0] for name in config.server.joint_names]

    def clear(pose, endpoint_only=False, origin=start):
        return clear_joint_path(model, data, addresses, origin, np.array(pose.joints),
                                endpoint_only=endpoint_only)

    if clear(result.pose, endpoint_only=result.within_tolerance and not direct):
        return result, None
    print("MuJoCo detected contact at the projected pose or along its approach. Checking alternatives.")
    center = np.array(result.pose.position)
    radial = center - data.joint("arm_shoulder_pan").xanchor
    radial[2] = 0
    directions = [np.array([0., 0., 1.])]
    if np.linalg.norm(radial) > 1e-6:
        directions.append(radial / np.linalg.norm(radial))

    # Rank the checked alternatives with RUA's full-pose IK units (metres and radians).
    best = None
    best_score = math.inf
    best_via = None
    # Unfold from the resting posture before approaching a cramped target.
    via = (np.array(config.lower_limits) + config.upper_limits) / 2
    if not clear_joint_path(model, data, addresses, start, via):
        via = None

    def consider(candidate):
        nonlocal best, best_score, best_via
        pose = candidate.pose
        distance = np.linalg.norm(position - pose.position)
        angle = None if orientation is None else angle_between(orientation, pose.quaternion)
        score = math.hypot(distance, angle or 0.0)
        through_via = via is not None and clear(pose, origin=via)
        if not through_via and not clear(pose):
            return False
        if score < best_score:
            best_score = score
            best_via = via if through_via else None
            best = candidate.model_copy(update={
                "pose": pose.model_copy(update={"position_error_meters": distance,
                                                "orientation_error_radians": angle}),
                "within_tolerance": distance < IK_POSITION_M and (angle is None or angle < IK_ANGLE_RAD),
                "reason": "Selected a reachable alternative after checking MuJoCo contacts.",
            })
        return True

    consider(result)
    if best is not None and best.within_tolerance:
        return best, best_via
    if orientation is not None:
        consider(await preview(arm, position, None))
    for direction in directions:
        for offset in (0.015, 0.035, 0.065, 0.10, 0.16):
            candidate = await preview(arm, center + offset * direction, orientation)
            consider(candidate)
    if best is None:
        # Bracket a distant obstruction from a known arm configuration.
        data.qpos[addresses] = start if via is None else via
        mj.mj_fwdPosition(model, data)
        tool = data.body(f"arm_{config.tool_link}")
        anchor = tool.xpos.copy()
        consider(await preview(arm, anchor, quaternion(tool.xmat.reshape(3, 3))))
        near, far = anchor, center
        for _ in range(6):
            middle = (near + far) * 0.5
            if consider(await preview(arm, middle, orientation)):
                near = middle
            else:
                far = middle
    if best is None:
        raise MotionError("No reachable alternative with a clear simulated path was found. No trajectory sent.")
    return best, best_via


def plan_move(model, data, config, state, target, solution, duration, direct, via):
    """Fit intermediate XYZ samples, then let RUA time and check the continuous move."""
    names = [f"arm_{name}" for name in config.server.joint_names]
    joints = [model.joint(name) for name in names]
    addresses = [j.qposadr[0] for j in joints]
    dofs = [j.dofadr[0] for j in joints]
    gains = np.array([model.actuator(name).gainprm[0] for name in names])
    tool = data.body(f"arm_{config.tool_link}")
    start, end = np.array(state.measured_joints), np.array(solution.joints)
    origin = np.array(state.tool.position)
    distance = np.linalg.norm(target - origin)
    segments = 1 if direct else min(12, max(1, math.ceil(distance / 0.03)))
    if via is not None:
        segments = 2
    jac = np.empty((3, model.nv))
    goals = []
    data.qvel[:] = 0
    for i in range(1, segments + 1):
        u = i / segments
        point = origin + u * (target - origin)
        q = start + u * (end - start)
        if via is not None and i == 1:
            q = via
        # Only the endpoint constrains orientation. Intermediate IK can use
        # the two spare joint coordinates to follow the line continuously.
        for _ in range(80):
            data.qpos[addresses] = q
            mj.mj_forward(model, data)
            residual = point - tool.xpos
            if direct or i == segments or np.linalg.norm(residual) < 0.00005:
                break
            mj.mj_jacBody(model, data, jac, None, tool.id)
            j = jac[:, dofs]
            delta = j.T @ np.linalg.solve(j @ j.T + 1e-5 * np.eye(3), residual)
            q = np.clip(q + delta, config.lower_limits, config.upper_limits)
        else:
            raise MotionError(f"Cannot follow the straight line at {u:.0%}.")
        # At rest the simulated position servos must counter gravity. Offset
        # their setpoints by the static load divided by servo stiffness.
        command = np.clip(q + data.qfrc_bias[dofs] / gains, config.lower_limits, config.upper_limits)
        goals.append(JobJointsGoal(joints=command.tolist()))
    if via is not None:
        # Stop at the unfolded posture so the approach can reverse joint direction.
        return [JobMove(goal=g, max_joint_speed=1.35, at_seconds=duration / 2) for g in goals]
    return [JobMove(
        goal=goals[-1], max_joint_speed=1.35, at_seconds=duration,
        waypoints=[JobWaypoint(at=g, at_seconds=duration * i / segments)
                   for i, g in enumerate(goals[:-1], 1)],
    )]


def draw_target(viewer, origin, target, axes, direct):
    """Draw the desired line and the tool's final XYZ axes in world space."""
    scene = viewer.user_scn

    def line(a, b, color):
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_LINE, np.zeros(3), a, np.eye(3).ravel(),
                        np.array([*color, 1], dtype=np.float32))
        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_LINE, 4, a, b)
        scene.ngeom += 1

    with viewer.lock():
        # Append the path and tool axes to the base frame installed by open_viewer.
        if not direct:
            line(origin, target, [0, 1, 1])
        for axis, color in zip(axes.T, np.eye(3)):
            line(target, target + 0.04 * axis, color)


async def execute(arm, moves, viewer, model, data, config, gripper, base, basis, args, projection):
    """Observe measured motion until RUA finishes and the servos settle."""
    indices = [model.joint(f"arm_{name}").qposadr[0] for name in config.driven_joints]
    closed = gripper["closed_radians"]
    span = gripper["open_radians"] - closed
    samples = []
    task = asyncio.create_task(arm.run_job(moves, purpose="Move to a base-relative tool pose"))
    finished = None
    try:
        while viewer is None or viewer.is_running():
            state = await arm.state()
            if (state.fault or state.tool is None or state.sampled_unix_nano is None
                    or state.gripper_opening is None):
                raise MotionError(state.fault or "Missing tool feedback")
            stamp = int(state.sampled_unix_nano.root)
            if not samples:
                start = stamp
            t = (stamp - start) / 1e9
            pos = basis.T @ (np.array(state.tool.position) - base)
            quat = quaternion(basis.T @ rotation(state.tool.quaternion))
            if not samples or t > samples[-1][0]:
                samples.append([t, *pos, *quat, *state.measured_joints])
                last_update = time.monotonic()
            elif time.monotonic() - last_update > 5:
                raise MotionError("The simulator stopped reporting fresh arm measurements.")
            if viewer:
                data.time = t
                data.qpos[indices] = [*state.measured_joints, closed + span * state.gripper_opening]
                mj.mj_forward(model, data)
                viewer.sync()
            if finished is None and task.done():
                result = await task
                if not isinstance(result.phase, JobRunCompleted):
                    raise MotionError(f"RUA stopped the move. {result.phase}")
                finished = t
            if finished is not None and t >= finished + 0.35:
                break
            await asyncio.sleep(0.02)
        else:
            raise MotionError("Viewer closed before the motion finished.")
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw",
                             *[f"{name}_rad" for name in config.server.joint_names]])
            writer.writerows(samples)
    print("Measured XYZ (mm)", *(f"{v:.3f}" for v in pos * 1000))
    print("Measured RPY in base_link (deg)", *(f"{v:.3f}" for v in rpy_degrees(quat)))
    print("Measured quaternion (XYZW)", *(f"{v:.6f}" for v in quat))
    summary, reached = pose_error(pos, quat, args.position, args.orientation)
    print("Relative to requested pose   " + summary)
    status = "Reached requested pose"
    if not projection.within_tolerance:
        pose = projection.pose
        selected_position = basis.T @ (np.array(pose.position) - base)
        selected_orientation = quaternion(basis.T @ rotation(pose.quaternion))
        summary, reached = pose_error(pos, quat, selected_position, selected_orientation)
        print("Relative to selected pose    " + summary)
        status = "Reached approximate pose"
    if not reached:
        raise MotionError("Final tracking error exceeds tolerance (2 mm, 1 degree).")
    print(status)
    if viewer:
        viewer.set_texts((None, None, f"{status}   /   {summary}", ""))
        while viewer.is_running():
            viewer.sync()
            await asyncio.sleep(0.05)


async def run(args, url, configs, gripper):
    config = configs["arm"]
    model, data = build_scene(configs, MujocoSettings())
    base_body = data.body("arm_base_link")
    base = base_body.xpos.copy()
    basis = base_body.xmat.reshape(3, 3).copy()
    target = base + basis @ args.position
    orientation = None if args.orientation is None else quaternion(basis @ rotation(args.orientation))
    print("Target XYZ (mm)", *(f"{v:.3f}" for v in args.position * 1000))
    if args.orientation is not None:
        print("Target RPY in base_link (deg)", *(f"{v:.3f}" for v in rpy_degrees(args.orientation)))
    async with RuaClient(url) as client:
        arm = client.arm("arm")
        await client.wait_for_state(lambda s: bool(s.arms and s.arms[0].measured_joints))
        async with client.session(record=False):
            if not (await arm.enable()).completed:
                raise MotionError("RUA could not enable the simulated arm.")
            await asyncio.sleep(0.25)
            initial = await solve_target(arm, target, orientation, data.joint("arm_shoulder_pan").xanchor)
            state = await arm.state()
            if state.fault or state.tool is None or state.gripper_opening is None:
                raise MotionError(state.fault or "No initial tool feedback")
            data.joint("arm_gripper").qpos[0] = gripper["closed_radians"] + state.gripper_opening * (
                gripper["open_radians"] - gripper["closed_radians"]
            )
            for joint_path in ((True,) if args.direct else (False, True)):
                projection, via = await check_simulated_projection(
                    arm, model, data, config, state, initial, target, orientation, joint_path)
                solution = projection.pose
                approximate = not projection.within_tolerance
                direct = joint_path or approximate or via is not None
                endpoint = np.array(solution.position) if approximate else target
                try:
                    moves = plan_move(model, data, config, state, endpoint, solution, args.duration, direct, via)
                    break
                except MotionError as error:
                    if direct:
                        raise
                    print(f"{error} Checking a joint-space approach.")
            print(f"POSE_APPROXIMATED={int(approximate)}")
            if approximate:
                print(projection.reason or "RUA projected the target outside the requested tolerance.")
                target = endpoint
                orientation = solution.quaternion
                selected_position = basis.T @ (target - base)
                selected_orientation = quaternion(basis.T @ rotation(orientation))
                print("Selected XYZ (mm)", *(f"{v:.3f}" for v in selected_position * 1000))
                print("Selected RPY in base_link (deg)", *(f"{v:.3f}" for v in rpy_degrees(selected_orientation)))
            count = sum(len(step.waypoints or []) for step in moves) + len(moves) - 1
            print(f"Planned {count} intermediate waypoint{'s' if count != 1 else ''}. Minimum duration {args.duration:g} s.")
            with ExitStack() as stack:
                viewer = None
                if not args.headless:
                    cam = camera(configs)
                    cam.lookat[:] = (base + target) * 0.5 + basis[:, 2] * 0.06
                    cam.distance = max(0.66, 1.7 * np.linalg.norm(target - base))
                    for name, angle in zip(config.server.joint_names, state.measured_joints, strict=True):
                        data.joint(f"arm_{name}").qpos[0] = angle
                    viewer = stack.enter_context(open_viewer(model, data, cam))
                    draw_target(viewer, np.array(state.tool.position), target,
                                rotation(solution.quaternion if orientation is None else orientation), direct)
                    label = "Moving to approximate pose" if approximate else "Moving to target"
                    viewer.set_texts((None, None, f"SO-101   /   {label}", ""))
                await execute(arm, moves, viewer, model, data, config, gripper, base, basis, args, projection)


if __name__ == "__main__":
    args = parse_args()
    with simulation() as (url, configs, gripper, plant):
        try:
            asyncio.run(run(args, url, configs, gripper))
        except MotionError as error:
            sys.exit(str(error))
        except KeyboardInterrupt:
            sys.exit(130)
