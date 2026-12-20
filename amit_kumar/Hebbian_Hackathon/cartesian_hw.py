#!/usr/bin/env python3
"""Preview and execute base-relative SO-101 poses through a running RUA server."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
VENV = ROOT / "rua/examples/mujoco_sim/.venv"

# Prefer an installed SDK. Also support the source build made by setup.sh.
if importlib.util.find_spec("hebbian_rua") is None:
    if Path(sys.prefix) == VENV:
        sys.path.insert(0, str(ROOT / "rua"))
    elif __name__ == "__main__" and (VENV / "bin/python").is_file():
        os.execv(str(VENV / "bin/python"), [str(VENV / "bin/python"), __file__, *sys.argv[1:]])
    elif __name__ == "__main__":
        sys.exit("Install hebbian-rua in your Python environment, or run ./setup.sh.")

from hebbian_rua import HttpError, RuaClient
from hebbian_rua.client.contract.server_api import (
    ArmMode,
    ControllerKind,
    FinishedCommand,
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
    JobWaypoint,
    PosePreviewCandidate,
    PreviewPose,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.server_types import CameraUnavailable


def rpy_quaternion(rpy):
    """Fixed-axis roll, pitch, yaw (Rz Ry Rx), returned in XYZW order."""
    roll, pitch, yaw = (math.radians(angle) / 2 for angle in rpy)
    cr, cp, cy = map(math.cos, (roll, pitch, yaw))
    sr, sp, sy = map(math.sin, (roll, pitch, yaw))
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def rotate_z(position, yaw):
    x, y, z = position
    c, s = math.cos(yaw), math.sin(yaw)
    return [c * x - s * y, s * x + c * y, z]


def rotate_orientation(quaternion, yaw):
    x, y, z, w = quaternion
    c, s = math.cos(yaw / 2), math.sin(yaw / 2)
    return [c * x - s * y, s * x + c * y, c * z + s * w, c * w - s * z]


def base_frame(state):
    if state.base_pose is None:
        return [0.0, 0.0, 0.0], 0.0
    return state.base_pose.position_meters, state.base_pose.yaw_radians


def relative_pose(state, pose):
    base, yaw = base_frame(state)
    position = rotate_z([p - b for p, b in zip(pose.position, base, strict=True)], -yaw)
    return position, rotate_orientation(pose.quaternion, -yaw)


def print_pose(label, position, orientation):
    print(f"{label} XYZ (mm)", *(f"{value * 1000:.3f}" for value in position))
    print(f"{label} quaternion (XYZW)", *(f"{value:.6f}" for value in orientation))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", help="RUA API origin (defaults to RUA_API_URL or localhost)")
    parser.add_argument("--robot", help="Robot ID or alias (defaults to RUA_ROBOT)")
    parser.add_argument("--arm", help="Arm name (defaults to the server's only arm)")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--xyz", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Target relative to base_link in metres")
    action.add_argument("--xyz-mm", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Target relative to base_link in millimetres")
    action.add_argument("--state", action="store_true", help="Read current arm and tool state")
    action.add_argument("--list-cameras", action="store_true", help="List RUA camera names")
    action.add_argument("--snapshot", type=Path, metavar="FILE", help="Save a camera JPEG")
    orientation = parser.add_mutually_exclusive_group()
    orientation.add_argument("--rpy-deg", nargs=3, type=float, metavar=("ROLL", "PITCH", "YAW"),
                             help="Fixed-axis orientation relative to base_link in degrees")
    orientation.add_argument("--quat", nargs=4, type=float, metavar=("X", "Y", "Z", "W"),
                             help="Tool orientation relative to base_link, XYZW quaternion")
    parser.add_argument("--duration", type=float, default=2.5, help="Minimum move time in seconds")
    parser.add_argument("--speed", type=float, default=0.25, help="Maximum joint speed in rad/s")
    parser.add_argument("--direct", action="store_true", help="Use a joint-space path to the Cartesian goal")
    parser.add_argument("--execute", action="store_true", help="Execute the previewed motion")
    parser.add_argument("--enable-and-return", action="store_true",
                        help="If disabled, enable for one move and return to the starting pose before disabling")
    parser.add_argument("--record", action="store_true", help="Request recording even when optional")
    parser.add_argument("--camera", help="Snapshot camera (RUA_WRIST_CAMERA or wrist), or require this feed during motion")
    args = parser.parse_args()
    args.position = args.xyz if args.xyz is not None else (
        [value / 1000 for value in args.xyz_mm] if args.xyz_mm is not None else None
    )
    if args.position is None:
        if args.execute or args.enable_and_return or args.rpy_deg is not None or args.quat is not None:
            parser.error("Motion options require --xyz or --xyz-mm.")
    elif not all(math.isfinite(value) for value in args.position):
        parser.error("XYZ coordinates must be finite.")
    if args.enable_and_return and not args.execute:
        parser.error("--enable-and-return requires --execute.")
    if not all(math.isfinite(value) and value > 0 for value in (args.speed, args.duration)):
        parser.error("Speed and duration must be positive and finite.")
    args.orientation = None
    if args.rpy_deg is not None:
        if not all(math.isfinite(value) for value in args.rpy_deg):
            parser.error("Roll, pitch and yaw must be finite.")
        args.orientation = rpy_quaternion(args.rpy_deg)
    elif args.quat is not None:
        norm = math.hypot(*args.quat)
        if not math.isfinite(norm) or norm == 0:
            parser.error("Supply a finite, nonzero XYZW quaternion.")
        args.orientation = [value / norm for value in args.quat]
    return args


def check_state(state):
    if state.fault or state.active_trip or state.interlocks:
        raise RuntimeError(f"Arm cannot move: {state.fault or state.active_trip or state.interlocks}")
    if state.mode not in (ArmMode.disabled, ArmMode.holding) or state.active_command is not None:
        raise RuntimeError(f"Arm is busy or unavailable ({state.mode}).")
    if state.tool is None or state.sampled_unix_nano is None or not state.measured_joints:
        raise RuntimeError("RUA has no measured joint and tool feedback.")
    if state.controller != ControllerKind.ik:
        raise RuntimeError("Cartesian joint planning requires a RUA IK controller.")


async def plan_move(arm, state, args):
    """Preview a Cartesian endpoint and optional intermediate XYZ samples in RUA."""
    base, yaw = base_frame(state)
    target = [b + p for b, p in zip(base, rotate_z(args.position, yaw), strict=True)]
    orientation = None if args.orientation is None else QuaternionOrientation(
        quaternion=rotate_orientation(args.orientation, yaw)
    )
    origin = state.tool.position
    segments = 1 if args.direct else math.ceil(min(12, max(1, math.dist(origin, target) / 0.03)))
    candidates = [
        PosePreviewCandidate(
            id=str(uuid4()),
            pose=PreviewPose(
                position=[a + (b - a) * i / segments for a, b in zip(origin, target, strict=True)],
                orientation=orientation if i == segments else None,
                max_joint_speed=args.speed,
            ),
        )
        for i in range(1, segments + 1)
    ]
    batch = await arm.preview_poses(candidates)
    goals = []
    for i, (candidate, result) in enumerate(zip(candidates, batch.results, strict=True), 1):
        if result.id != candidate.id:
            raise RuntimeError("RUA returned an unexpected preview identifier.")
        answer = result.answer
        if isinstance(answer, PreviewRefused):
            raise RuntimeError(f"Preview {i}/{segments} refused: {answer.detail}")
        outcome = answer.projection.outcome
        if not isinstance(outcome, ProjectedPoseOutcome) or not outcome.within_tolerance:
            raise RuntimeError(f"Preview {i}/{segments} outside tolerance: {outcome.reason}")
        goals.append(JobJointsGoal(joints=outcome.pose.joints))
    print_pose("Previewed target", *relative_pose(state, outcome.pose))
    print(f"{segments - 1} intermediate waypoints; speed {args.speed:g} rad/s; "
          f"minimum duration {args.duration:g} s.")
    return JobMove(
        goal=goals[-1],
        waypoints=[JobWaypoint(at=goal, at_seconds=args.duration * i / segments)
                   for i, goal in enumerate(goals[:-1], 1)],
        at_seconds=args.duration,
        max_joint_speed=args.speed,
    )


async def execute_move(arm, state, move):
    # A server-owned job continues after disconnect. Keep its durable handle so
    # interruption requests an actual stop, including during job admission.
    startup = asyncio.create_task(arm.start_job(
        [move], expected_revision=state.revision, purpose="Hardware Cartesian tool move"
    ))
    execution = None
    try:
        execution = await asyncio.shield(startup)
        print(f"RUA job {execution.id}", flush=True)
        result = await execution.wait()
    except BaseException as original:
        if execution is None and startup.done() and not isinstance(original, asyncio.CancelledError):
            raise
        try:
            async with asyncio.timeout(15):
                if execution is None:
                    # If admission itself failed, it has no confirmed job handle.
                    execution = await startup
                await execution.cancel()
                stopped = await execution.wait()
                print(f"Interrupted job outcome: {stopped.phase}", file=sys.stderr)
        except Exception as error:
            print(f"Could not confirm cancellation: {error}. Check the RUA viewer.", file=sys.stderr)
        raise
    if not isinstance(result.phase, JobRunCompleted):
        raise RuntimeError(f"RUA move did not complete: {result.phase}")
    [record] = [entry.record for step in result.steps for entry in step if entry.arm == arm.name]
    if not isinstance(record.phase, FinishedCommand):
        raise RuntimeError("RUA did not return a finished motion command.")
    return int(record.phase.completion.finished_unix_nano)


async def wait_for_holding(client, name, after=0):
    # The completion HTTP response can arrive before the telemetry stream
    # catches up. Wait for a holding sample from after the command's completion.
    def ready(snapshot):
        return any(
            state.arm == name and (
                state.fault or state.active_trip or state.interlocks
                or (state.mode == ArmMode.holding and state.active_command is None
                    and state.sampled_unix_nano is not None
                    and int(state.sampled_unix_nano.root) >= after)
            )
            for state in snapshot.arms
        )

    snapshot = await client.wait_for_state(ready)
    state = next(state for state in snapshot.arms if state.arm == name)
    check_state(state)
    if state.mode != ArmMode.holding:
        raise RuntimeError("RUA did not report a holding arm.")
    return state


def access_token(api_url):
    token = os.getenv("RUA_API_TOKEN")
    if token or os.getenv("RUA_USE_CLI_AUTH") != "1":
        return token
    if not api_url:
        raise RuntimeError("Set RUA_API_URL to the API origin from rua auth status.")
    local_cli = ROOT / "rua/target/debug/rua"
    cli = local_cli if local_cli.is_file() else "rua"
    result = subprocess.run(
        [cli, "auth", "token", "--api-url", api_url],
        stdout=subprocess.PIPE, text=True, timeout=30,
    )
    if result.returncode:
        raise RuntimeError(f"RUA Cloud authentication failed. Check {cli} auth status.")
    return json.loads(result.stdout)["access_token"]


async def run(args):
    local_env = ROOT / ".env"
    load_environment(local_env if local_env.is_file() else None)
    api_url = args.api_url or os.getenv("RUA_API_URL")
    async with RuaClient(api_url, robot=args.robot, bearer_token=access_token(api_url)) as client:
        if args.list_cameras:
            try:
                print("\n".join(await client.camera_names()) or "No cameras registered.")
            except HttpError as error:
                if error.status == 404:
                    raise RuntimeError("Camera service is unavailable on this RUA server.") from error
                raise
            return
        if args.snapshot:
            camera = args.camera or os.getenv("RUA_WRIST_CAMERA") or "wrist"
            frame = await client.camera_jpeg(camera)
            args.snapshot.write_bytes(frame.jpeg)
            print(f"Saved {camera} camera to {args.snapshot}")
            return

        name = await client.resolve_arm_name(args.arm)
        arm = client.arm(name, required_cameras=(args.camera,) if args.camera else ())
        state = await arm.state()
        print(f"Arm {name}: {state.mode}")
        if state.tool is not None:
            print_pose("Measured", *relative_pose(state, state.tool))
        if args.state:
            print("Joint angles (rad)", *state.measured_joints)
            if state.fault or state.active_trip or state.interlocks:
                print(f"Arm status: {state.fault or state.active_trip or state.interlocks}")
            return
        check_state(state)
        if not args.execute:
            await plan_move(arm, state, args)
            print("Preview complete. Pass --execute to move the arm.")
            return

        record = args.record or (await client.get_server_capabilities()).recording_required
        async with client.session(record=record):
            state = await arm.state()
            check_state(state)
            enabled_here = state.mode == ArmMode.disabled
            if enabled_here:
                if not args.enable_and_return:
                    raise RuntimeError("Enable the arm in the RUA viewer, or use --enable-and-return.")
                # Check reachability before powering the motors.
                await plan_move(arm, state, args)
                enabled = await arm.enable(expected_revision=state.revision)
                if not enabled.completed:
                    raise RuntimeError(f"Could not enable arm: {enabled.detail}")
            try:
                state = await wait_for_holding(client, name)
                move = await plan_move(arm, state, args)
                finished = await execute_move(arm, state, move)
                final = await wait_for_holding(client, name, finished)
                position, orientation = relative_pose(final, final.tool)
                print_pose("Final measured", position, orientation)
                error_mm = math.dist(position, args.position) * 1000
                print(f"Position error {error_mm:.3f} mm")
                angle = 0.0
                if args.orientation is not None:
                    dot = abs(sum(a * b for a, b in zip(orientation, args.orientation, strict=True)))
                    angle = math.degrees(2 * math.acos(min(1.0, dot)))
                    print(f"Orientation error {angle:.3f} deg")
                if error_mm > 2.0 or angle > 1.0:
                    raise RuntimeError("Final tracking error exceeds 2 mm or 1 degree.")
            except BaseException:
                if enabled_here:
                    print("Inspect the arm in the RUA viewer before disabling it.", file=sys.stderr)
                raise
            if enabled_here:
                disabled = await arm.disable(expected_revision=final.revision)
                if not disabled.completed:
                    raise RuntimeError(f"Could not return and disable arm: {disabled.detail}")
                print("Returned to the starting pose and disabled the arm.")


if __name__ == "__main__":
    try:
        asyncio.run(run(parse_args()))
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired, CameraUnavailable) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
