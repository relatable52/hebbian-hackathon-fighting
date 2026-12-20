#!/usr/bin/env python3
"""Check or move an SO-101 to joint home or a base-relative Cartesian pose."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from io import BytesIO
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
    KnownCommandOutcome,
    PosePreviewCandidate,
    PreviewPose,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
    RecordedMove,
)
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.server_types import CameraUnavailable


# Fixed arm reference in calibrated joint coordinates, independent of where
# the arm was enabled. RUA controls the gripper separately.
HOME_RADIANS = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 0.0,
    "elbow_flex": 0.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
}
HOME_TOLERANCE_DEG = 1.0
POSITION_TOLERANCE_MM = 2.0
ORIENTATION_TOLERANCE_DEG = 1.0
HOME_TRIM_JOINTS = {"shoulder_lift", "elbow_flex"}
MAX_HOME_TRIM_DEG = 1.5
MAX_CARTESIAN_TRIM_MM = 20.0
MAX_CARTESIAN_TRIM_DEG = 2.0
TRIM_SPEED_RAD_S = 0.05
SETTLE_NS = 750_000_000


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


def pose_error(state, pose, args):
    position, orientation = relative_pose(state, pose)
    if not all(map(math.isfinite, position + orientation)):
        raise RuntimeError("Non-finite tool pose.")
    error_mm = math.dist(position, args.position) * 1000
    angle = 0.0
    if args.orientation is not None:
        dot = abs(sum(a * b for a, b in zip(orientation, args.orientation, strict=True)))
        angle = math.degrees(2 * math.acos(min(1.0, dot)))
    return error_mm, angle


def within_tolerance(error_mm, angle):
    return error_mm <= POSITION_TOLERANCE_MM and angle <= ORIENTATION_TOLERANCE_DEG


def report_tracking(state, args):
    error_mm, angle = pose_error(state, state.tool, args)
    print(f"Position error {error_mm:.3f} mm")
    if args.orientation is not None:
        print(f"Orientation error {angle:.3f} deg")
    return error_mm, angle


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
    action.add_argument("--home", action="store_true",
                        help="Check the fixed joint reference. Add --execute to move there and verify it.")
    action.add_argument("--state", action="store_true", help="Read current arm and tool state")
    action.add_argument("--list-cameras", action="store_true", help="List RUA camera names")
    action.add_argument("--live", action="store_true", help="Watch refreshed camera frames in a window (Q to quit)")
    action.add_argument("--snapshot", type=Path, metavar="FILE", help="Save a camera JPEG")
    parser.add_argument("--trim", action="store_true",
                        help="Preview one slow correction while holding a completed home or XYZ move. "
                             "Add --execute to apply it. Never starts the original move.")
    orientation = parser.add_mutually_exclusive_group()
    orientation.add_argument("--rpy-deg", nargs=3, type=float, metavar=("ROLL", "PITCH", "YAW"),
                             help="Fixed-axis orientation relative to base_link in degrees")
    orientation.add_argument("--quat", nargs=4, type=float, metavar=("X", "Y", "Z", "W"),
                             help="Tool orientation relative to base_link, XYZW quaternion")
    parser.add_argument("--duration", type=float, default=2.5, help="Minimum move time in seconds")
    parser.add_argument("--speed", type=float, default=0.25, help="Maximum joint speed in rad/s")
    parser.add_argument("--direct", action="store_true", help="Use a joint-space path to the Cartesian goal")
    parser.add_argument("--execute", action="store_true", help="Execute the selected motion")
    parser.add_argument("--enable-and-return", action="store_true",
                        help="If disabled, enable for one move and return to the starting pose before disabling")
    parser.add_argument("--record", action="store_true", help="Request recording even when optional")
    parser.add_argument("--camera", help="Camera for --live or --snapshot (RUA_WRIST_CAMERA or wrist), or require this feed during motion")
    args = parser.parse_args()
    args.position = args.xyz if args.xyz is not None else (
        [value / 1000 for value in args.xyz_mm] if args.xyz_mm is not None else None
    )
    if args.home:
        if args.enable_and_return or args.direct or args.rpy_deg is not None or args.quat is not None:
            parser.error("--home uses fixed joint angles. Omit Cartesian options and --enable-and-return.")
    elif args.position is None:
        if args.execute or args.trim or args.enable_and_return or args.rpy_deg is not None or args.quat is not None:
            parser.error("Select --home, --xyz or --xyz-mm for motion.")
    elif not all(math.isfinite(value) for value in args.position):
        parser.error("XYZ coordinates must be finite.")
    if args.enable_and_return and not args.execute:
        parser.error("--enable-and-return requires --execute.")
    if not all(math.isfinite(value) and value > 0 for value in (args.speed, args.duration)):
        parser.error("Speed and duration must be positive and finite.")
    if args.trim:
        if args.enable_and_return:
            parser.error("--trim requires an arm already holding a completed move. Omit --enable-and-return.")
        args.speed = min(args.speed, TRIM_SPEED_RAD_S)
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
    print_pose("Nominal IK target" if args.trim else "Previewed target", *relative_pose(state, outcome.pose))
    if args.trim and not within_tolerance(*pose_error(state, outcome.pose, args)):
        raise RuntimeError("The preview itself misses the requested tolerance. Cannot trim this pose.")
    print(f"{segments - 1} intermediate waypoints; speed {args.speed:g} rad/s; "
          f"minimum duration {args.duration:g} s.")
    return JobMove(
        goal=goals[-1],
        waypoints=[JobWaypoint(at=goal, at_seconds=args.duration * i / segments)
                   for i, goal in enumerate(goals[:-1], 1)],
        at_seconds=args.duration,
        max_joint_speed=args.speed,
    )


async def execute_move(arm, state, move, *, purpose):
    # A server-owned job continues after disconnect. Keep its durable handle so
    # interruption requests an actual stop, including during job admission.
    startup = asyncio.create_task(arm.start_job(
        [move], expected_revision=state.revision, purpose=purpose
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


def check_arm_joints(names, state):
    if len(names) != len(HOME_RADIANS) or set(names) != HOME_RADIANS.keys():
        raise RuntimeError(f"Expected the five SO-101 arm joints, received {names}.")
    if len(state.measured_joints) != len(names) or not all(map(math.isfinite, state.measured_joints)):
        raise RuntimeError("Incomplete or non-finite joint feedback.")


def report_home(names, state):
    """Compare encoder feedback with the fixed reference in server joint order."""
    check_arm_joints(names, state)
    print(f"{'Joint':<16} {'Target °':>10} {'Measured °':>12} {'Error °':>10}")
    max_error = 0.0
    for name, angle in zip(names, state.measured_joints, strict=True):
        target = math.degrees(HOME_RADIANS[name])
        measured = math.degrees(angle)
        error = measured - target
        print(f"{name:<16} {target:10.3f} {measured:12.3f} {error:+10.3f}")
        max_error = max(max_error, abs(error))
    print(f"Max joint error {max_error:.3f}° (tolerance {HOME_TOLERANCE_DEG:g}°)")
    return max_error <= HOME_TOLERANCE_DEG


def check_same_hold(state, sample):
    if (sample.mode != ArmMode.holding or sample.revision != state.revision
            or sample.commanded_joints != state.commanded_joints
            or sample.last_command is None or sample.last_command.command_id != state.last_command.command_id):
        raise RuntimeError("Arm command or revision changed during the trim check.")


async def sample_tracking(client, names, state):
    """Measure steady encoder minus setpoint errors during a single completed hold."""
    check_arm_joints(names, state)
    target = state.commanded_joints
    record = state.last_command
    if (state.mode != ArmMode.holding or record is None
            or not isinstance(record.command, RecordedMove)
            or not isinstance(record.phase, FinishedCommand)
            or record.phase.completion.outcome != KnownCommandOutcome.completed
            or record.command.pose_limited or record.command.path_limited
            or not target or len(target) != len(names) or not all(map(math.isfinite, target))
            or record.command.destination_joints != target):
        raise RuntimeError("Trim requires a completed, unrestricted move still holding its setpoints.")

    # Compare distinct server samples, even when the client receives cached state.
    samples = [state.measured_joints]
    for _ in range(4):
        after = int(state.sampled_unix_nano.root) + 150_000_000
        sample = await wait_for_holding(client, state.arm, after)
        check_arm_joints(names, sample)
        check_same_hold(state, sample)
        samples.append(sample.measured_joints)
        state = sample

    mean_errors = []
    for i, name in enumerate(names):
        errors = [math.degrees(joints[i] - target[i]) for joints in samples]
        if max(errors) - min(errors) > 0.25 or max(map(abs, errors)) > 3.0:
            raise RuntimeError(f"Check {name} for motion, load or contact before trimming.")
        mean_errors.append(math.fsum(errors) / len(errors))
    return state, mean_errors


async def plan_cartesian(client, arm, state, args):
    """Plan a regular move or one local correction of a held Cartesian endpoint."""
    if not args.trim:
        return state, await plan_move(arm, state, args)

    names = (await client.state()).joint_names
    state, errors = await sample_tracking(client, names, state)
    error_mm, angle = report_tracking(state, args)
    if within_tolerance(error_mm, angle):
        print("Already within tolerance. No correction needed.")
        return state, None
    if error_mm > MAX_CARTESIAN_TRIM_MM:
        raise RuntimeError(f"Trim requires holding within {MAX_CARTESIAN_TRIM_MM:g} mm of the target.")

    # RUA may choose a different IK solution for the same XYZ. Only accept
    # solutions near the held joint goal. Account for measured bias once.
    nominal = await plan_move(arm, state, args)
    # An IK round trip can take long enough for another command to start.
    latest = await arm.state()
    check_state(latest)
    check_arm_joints(names, latest)
    check_same_hold(state, latest)
    corrected = []
    print(f"{'Joint':<16} {'Held °':>10} {'Error °':>10} {'Proposed °':>12}")
    for name, held, measured, desired, bias in zip(
        names, latest.commanded_joints, latest.measured_joints, nominal.goal.joints, errors, strict=True
    ):
        if abs(math.degrees(measured - held) - bias) > 0.25:
            raise RuntimeError(f"{name} moved during the preview. Inspect the arm before trimming.")
        if not math.isfinite(desired) or abs(math.degrees(desired - held)) > 1.0:
            raise RuntimeError(f"Preview differs from the held command by over 1° at {name}. Refusing trim.")
        proposed = desired - math.radians(bias)
        step = math.degrees(proposed - held)
        if max(abs(bias), abs(step)) > MAX_CARTESIAN_TRIM_DEG:
            raise RuntimeError(f"{name} exceeds the {MAX_CARTESIAN_TRIM_DEG:g}° trim limit. Check the arm.")
        print(f"{name:<16} {math.degrees(held):10.3f} {bias:+10.3f} {math.degrees(proposed):12.3f}")
        corrected.append(proposed)
    return latest, JobMove(goal=JobJointsGoal(joints=corrected), at_seconds=args.duration,
                           max_joint_speed=args.speed)


async def plan_home_trim(client, names, state):
    """Estimate a single correction from a stationary, uncompensated home hold."""
    target = [HOME_RADIANS[name] for name in names]
    if state.commanded_joints != target:
        raise RuntimeError("Trim requires a completed move holding the original home setpoints.")
    state, errors = await sample_tracking(client, names, state)
    corrected = target.copy()
    for i, (name, error) in enumerate(zip(names, errors, strict=True)):
        if abs(error) <= HOME_TOLERANCE_DEG:
            continue
        if name not in HOME_TRIM_JOINTS:
            raise RuntimeError(f"{name} is outside tolerance. Trim only covers shoulder lift and elbow flex.")
        # Apply a fraction of the static error to the command. Verification
        # always compares the raw encoder readings with the original reference.
        offset = -math.copysign(min(0.75 * abs(error), MAX_HOME_TRIM_DEG), error)
        corrected[i] += math.radians(offset)
    if corrected == target:
        raise RuntimeError("No persistent error above tolerance. Recheck with --home.")
    print("Proposed joint setpoints (deg)", *(f"{math.degrees(q):.3f}" for q in corrected), flush=True)
    return state, corrected


async def home(client, arm, args):
    # Require a new measurement even when the last reported pose was at home.
    initial = await arm.state()
    check_state(initial)
    stamp = int(initial.sampled_unix_nano.root)
    snapshot = await client.wait_for_state(lambda robot: any(
        item.arm == arm.name and item.sampled_unix_nano is not None
        and int(item.sampled_unix_nano.root) > stamp for item in robot.arms
    ))
    state = next(item for item in snapshot.arms if item.arm == arm.name)
    check_state(state)
    names = snapshot.joint_names
    print(f"Arm {arm.name}: {state.mode}")
    print_pose("Measured", *relative_pose(state, state.tool))
    at_home = report_home(names, state)
    if args.execute and state.mode != ArmMode.holding:
        raise RuntimeError("Enable the arm and confirm holding before running --home --execute.")
    if args.trim and not at_home and not args.execute:
        await plan_home_trim(client, names, state)
        print("Preview only. Use --home --trim --execute to apply one correction.")
    if args.execute and not at_home:
        record = args.record or (await client.get_server_capabilities()).recording_required
        async with client.session(record=record):
            if args.trim:
                state, target = await plan_home_trim(client, names, state)
                purpose = "Correct steady SO-101 joint error at home"
            else:
                target = [HOME_RADIANS[name] for name in names]
                purpose = "Move SO-101 to fixed joint home"
            move = JobMove(goal=JobJointsGoal(joints=target), at_seconds=args.duration, max_joint_speed=args.speed)
            finished = await execute_move(arm, state, move, purpose=purpose)
            # Allow settling before reading the final position from telemetry.
            final = await wait_for_holding(client, arm.name, finished + SETTLE_NS)
            print_pose("Final measured", *relative_pose(final, final.tool))
            at_home = report_home(names, final)
    print(f"HOME_VERIFIED={int(at_home)}", flush=True)
    if not at_home:
        raise RuntimeError("Measured joints are outside the home tolerance.")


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


def is_new_frame(previous, frame):
    if previous is None:
        return True
    if frame.captured_at_unix_ns is None:
        return frame.jpeg != previous.jpeg
    return frame.captured_at_unix_ns != previous.captured_at_unix_ns


def camera_status(frame, received, problem):
    """Track time since the image changed separately from its capture age."""
    if frame is None:
        return (problem or "Connecting…"), ("Waiting for camera · Retrying" if problem else "")
    elapsed = time.monotonic() - received
    captured = frame.captured_at_unix_ns
    age = max(elapsed, (time.time_ns() - captured) / 1e9) if captured is not None else elapsed
    label = "Frame age" if captured is not None else "Since receipt"
    info = f"{label} {age:.1f} s"
    if problem:
        return info, "STALE · Camera interrupted · Retrying"
    if elapsed >= 2:
        return info, "STALE · Waiting for a new frame"
    if age >= 2:
        return info, "DELAYED · Frame is over 2 seconds old"
    return info, ""


async def show_camera(client, camera):
    """Display the latest SDK JPEG without opening a robot control session."""
    try:
        import tkinter as tk
        from PIL import Image, ImageOps, ImageTk
    except ImportError as error:
        raise RuntimeError("--live requires Tkinter and Pillow. Try the Python environment from ./setup.sh.") from error
    try:
        window = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError(f"--live needs a graphical desktop ({error}). Use --snapshot wrist.jpg instead.") from error

    window.title(f"RUA  ·  {camera}")
    window.geometry("800x630")
    window.minsize(420, 270)
    closed = asyncio.Event()
    window.protocol("WM_DELETE_WINDOW", closed.set)
    for key in ("<Escape>", "q", "Q"):
        window.bind(key, lambda event: closed.set())
    status = tk.Label(window, text=f"{camera}    |    Connecting…    |    Q to close", pady=5)
    status.pack(side="bottom", fill="x")
    view = tk.Label(window, bg="black", fg="white", text="Waiting for camera…", borderwidth=0)
    view.pack(fill="both", expand=True)
    warning = tk.Label(view, bg="#991b1b", fg="white", font=("TkDefaultFont", 12, "bold"), pady=8)

    # A successful SDK request can return the same old frame during a dropout.
    previous = None
    received = None
    problem = ""

    async def refresh():
        nonlocal previous, received, problem
        retry = 0.5
        while True:
            started = time.monotonic()
            try:
                async with asyncio.timeout(3):
                    frame = await client.camera_jpeg(camera)
                if is_new_frame(previous, frame):
                    size = (max(1, view.winfo_width()), max(1, view.winfo_height()))
                    with Image.open(BytesIO(frame.jpeg)) as image:
                        photo = ImageTk.PhotoImage(ImageOps.contain(image, size))
                    view.configure(image=photo, text="")
                    view.image = photo  # Tk keeps only the image name.
                    previous = frame
                    received = time.monotonic()
                    if problem:
                        print(f"{camera} is sending frames again.", flush=True)
                    problem = ""
                retry = 0.5
            except (CameraUnavailable, OSError, HttpError) as error:
                # Retry outages and bad JPEGs, but surface permanent HTTP errors.
                if isinstance(error, HttpError) and error.status not in (408, 429) and error.status < 500:
                    raise
                reason = "Request timed out" if isinstance(error, TimeoutError) else type(error).__name__
                if reason != problem:
                    print(f"{camera} interrupted ({str(error) or reason}). Retrying…", file=sys.stderr, flush=True)
                problem = reason
                await asyncio.sleep(retry)
                retry = min(2.0, retry * 2)
                continue
            await asyncio.sleep(max(0, started + 0.2 - time.monotonic()))

    print(f"Watching {camera}. Press Q or Escape to close.", flush=True)
    window.update()
    feed = asyncio.create_task(refresh())
    banner = ""
    try:
        while not closed.is_set() and not feed.done():
            info, alert = camera_status(previous, received, problem)
            status.configure(text=f"{camera}    |    {info}    |    Q to close")
            if alert != banner:
                banner = alert
                if banner:
                    warning.configure(text=banner)
                    warning.place(x=0, y=0, relwidth=1)
                else:
                    warning.place_forget()
            window.update()
            await asyncio.sleep(0.03)
    finally:
        feed.cancel()
        window.destroy()
        try:
            await feed
        except asyncio.CancelledError:
            pass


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
        if args.live or args.snapshot:
            camera = args.camera or os.getenv("RUA_WRIST_CAMERA") or "wrist"
            if args.live:
                await show_camera(client, camera)
                return
            frame = await client.camera_jpeg(camera)
            args.snapshot.write_bytes(frame.jpeg)
            print(f"Saved {camera} camera to {args.snapshot}")
            return

        name = await client.resolve_arm_name(args.arm)
        arm = client.arm(name, required_cameras=(args.camera,) if args.camera else ())
        if args.home:
            await home(client, arm, args)
            return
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
        if args.trim and state.mode != ArmMode.holding:
            raise RuntimeError("Trim requires an arm already holding a completed move.")
        if not args.execute:
            _, move = await plan_cartesian(client, arm, state, args)
            if move is not None:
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
                state, move = await plan_cartesian(client, arm, state, args)
                if move is None:
                    return
                purpose = "Correct steady Cartesian tracking error" if args.trim else "Hardware Cartesian tool move"
                finished = await execute_move(arm, state, move, purpose=purpose)
                final = await wait_for_holding(client, name, finished + SETTLE_NS)
                print_pose("Final measured", *relative_pose(final, final.tool))
                error_mm, angle = report_tracking(final, args)
                if not within_tolerance(error_mm, angle):
                    message = "Final tracking error exceeds tolerance (2 mm, 1° if orientation requested)."
                    if not args.trim and error_mm <= MAX_CARTESIAN_TRIM_MM:
                        message += " Check clearance and preview a correction with the same target and --trim, omitting --execute."
                    raise RuntimeError(message)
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
    except TimeoutError as error:
        sys.exit(str(error) or "Timed out waiting for RUA feedback.")
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired, CameraUnavailable) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
