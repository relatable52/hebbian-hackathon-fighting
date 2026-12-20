#!/usr/bin/env python3
"""Align an already held SO-101 wrist to a taught grey-key view. Preview by default."""
import argparse
import atexit
import base64
from concurrent.futures import ThreadPoolExecutor
import select
import asyncio
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / "rua/examples/mujoco_sim/.venv/bin/python"
if __name__ == "__main__" and Path(sys.prefix) != PYTHON.parent.parent and PYTHON.exists():
    os.execv(PYTHON, [str(PYTHON), "-u", __file__, *sys.argv[1:]])

import numpy as np
import cartesian_hw as hw
import key_review
from key_servo import check_view, from_views


_worker = None


def start_detector():
    """Warm OpenCV once, outside the frame age budget and before motor use."""
    global _worker
    if _worker is None:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "RUA_"))}
        _worker = subprocess.Popen(
            [os.getenv("VISION_PYTHON", "python3"), "-u", ROOT / "key_pose.py", "--wrist-worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, env=env)
        atexit.register(stop_detector)
        if (not select.select([_worker.stdout], [], [], 5)[0]
                or _worker.stdout.readline().strip() != b"READY"):
            raise RuntimeError("Cannot start the local wrist detector.")


def stop_detector():
    global _worker
    if _worker is not None:
        _worker.stdin.close()
        try:
            _worker.wait(timeout=1)
        except subprocess.TimeoutExpired:
            _worker.kill()
            _worker.wait()
        _worker.stdout.close()
        _worker = None


def detect(jpeg):
    start_detector()
    _worker.stdin.write(base64.b64encode(jpeg) + b"\n")
    if not select.select([_worker.stdout], [], [], .4)[0]:
        raise RuntimeError("Wrist detection timed out.")
    result = json.loads(_worker.stdout.readline())
    if "error" in result:
        raise ValueError(result["error"])
    return result


def check_hold(s, arm):
    hw.check_state(s)
    hw.check_arm_joints(list(hw.HOME_RADIANS), s)
    if not 0 <= time.time_ns()-int(s.sampled_unix_nano.root) <= 500_000_000:
        raise RuntimeError("Holding sample outside the 0 to 500 ms window.")
    record = s.last_command
    if (s.arm != arm.name or s.mode != hw.ArmMode.holding or s.recovery_issue
            or not all(abs(v) < .025 for v in s.measured_joint_velocities)
            or len(s.measured_joint_velocities) != 5 or not s.commanded_joints
            or s.gripper_opening is None or not .1 < s.gripper_opening <= 1
            or not record or not isinstance(record.command, hw.RecordedMove)
            or record.command.destination_joints != s.commanded_joints
            or record.command.path_limited or record.command.pose_limited
            or not isinstance(record.phase, hw.FinishedCommand)
            or record.phase.completion.outcome != hw.KnownCommandOutcome.completed
            or not math.dist(s.commanded_joints, s.measured_joints) < .05):
        raise RuntimeError("Expected a fresh, stationary hold after a completed move.")


async def timed_hold(s, arm):
    """Wait out small clock differences without accepting out-of-window telemetry."""
    hw.check_state(s)
    ahead = (int(s.sampled_unix_nano.root) - time.time_ns()) / 1e9
    if 0 < ahead <= .05:
        await asyncio.sleep(ahead + .001)
    check_hold(s, arm)
    return s


async def observe(client, arm, camera, held):
    check_hold(held, arm)
    after = int(held.sampled_unix_nano.root)
    async with asyncio.timeout(3):
        while True:
            frame = await client.camera_jpeg(camera)
            stamp = frame.captured_at_unix_ns
            if stamp and stamp > after and 0 <= time.time_ns()-stamp <= 500_000_000:
                break
            await asyncio.sleep(.05)
    detection = detect(frame.jpeg)
    async with asyncio.timeout(.5):
        state = await arm.state()
        while state.sampled_unix_nano and int(state.sampled_unix_nano.root) <= stamp:
            await timed_hold(state, arm)
            await asyncio.sleep(.02)
            state = await arm.state()
    await timed_hold(state, arm)
    hw.check_same_hold(held, state)
    if (math.dist(state.measured_joints, held.measured_joints) > .004
            or abs(state.gripper_opening-held.gripper_opening) > .01
            or not 0 <= time.time_ns()-stamp <= 500_000_000):
        raise RuntimeError("Stale wrist frame or motion during exposure.")
    sample = dict(arm=arm.name, camera=camera, q=state.measured_joints,
                  jaw=state.gripper_opening, **detection)
    check_view(sample, sample)
    return state, sample, stamp / 1e9


async def review_hold(client, arm, camera, reference, held):
    """Do the optional remote review once, without holding an unexecuted move."""
    held, first, stamp = await observe(client, arm, camera, held)
    held, second, stamp2 = await observe(client, arm, camera, held)
    for sample in (first, second):
        check_view(reference, sample)
        if math.dist(reference["head"], sample["head"]) > 14:
            raise ValueError("Outside the tracking window.")
    if stamp2 <= stamp or math.dist(first["head"], second["head"]) > 2:
        raise ValueError("Unstable key before review.")
    # Leave the RUA session's event loop responsive during the one API call.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(key_review.review, reference, first, second)
        while not pending.done():
            await asyncio.sleep(.05)
        pending.result()
    # Inference latency invalidates both frames. Discard all old state and
    # require a fresh view of the same hold before computing any correction.
    async with asyncio.timeout(3):
        current = await hw.wait_for_holding(client, arm.name, time.time_ns())
    await timed_hold(current, arm)
    hw.check_same_hold(held, current)
    if math.dist(current.measured_joints, held.measured_joints) > .004:
        raise RuntimeError("Wrist moved during review.")
    return current, second


async def align(client, arm, camera, views, execute, openai_review=False):
    reference = views[0]
    servo = from_views(*views)
    if (reference["arm"], reference["camera"]) != (arm.name, camera):
        raise ValueError("The calibration belongs to another arm or camera.")
    held = await timed_hold(await arm.state(), arm)
    reviewed = None
    if openai_review:
        held, reviewed = await review_hold(client, arm, camera, reference, held)
    while True:
        held, sample, stamp = await observe(client, arm, camera, held)
        check_view(reference, sample)
        if reviewed is not None:
            check_view(reviewed, sample)
            if math.dist(reviewed["head"], sample["head"]) > 2:
                raise ValueError("Key moved during review.")
            reviewed = None
        step = servo.update(sample["head"], stamp, time.time())
        print(f"Frame {servo.frames}  head {sample['head']}  target {reference['head']}")
        if step is None:
            print("WRIST_ALIGNED=1", "Measured joints", sample["q"])
            return held, sample
        if not step.any():
            await asyncio.sleep(.2)
            continue
        target = np.asarray(held.commanded_joints, dtype=float).copy()
        target[[0, 3]] += step
        relative = target - held.commanded_joints + sample["q"]
        check_view(reference, dict(sample, q=relative.tolist()))
        print("Correction in radians (shoulder pan, wrist flex)", step.tolist())
        if not execute:
            print("Preview only. No motion submitted.")
            return
        # Leave the other three commanded joints untouched, including their
        # existing load compensation. Do not submit a path of queued guesses.
        move = hw.JobMove(goal=hw.JobJointsGoal(joints=target.tolist()),
                          max_joint_speed=.03, at_seconds=.6)
        finish = await hw.execute_move(arm, held, move, purpose="Supervised key wrist alignment")
        held = await hw.wait_for_holding(client, arm.name, finish + hw.SETTLE_NS)
        await timed_hold(held, arm)
        if (int(held.last_command.phase.completion.finished_unix_nano) != finish
                or math.dist(held.commanded_joints, target) > 1e-5):
            raise RuntimeError("Unexpected command during wrist alignment.")


async def run(args):
    hw.load_environment(ROOT / ".env")
    if args.openai_review:
        key_review.require_key()
    camera = os.getenv("RUA_WRIST_CAMERA")
    if not camera or "wrist" not in camera.lower():
        raise ValueError("Set RUA_WRIST_CAMERA to the assigned wrist feed.")
    views = None
    if args.align:
        views = [json.loads(path.read_text()) for path in args.align]
        from_views(*views)
    start_detector()
    api = os.getenv("RUA_API_URL")
    async with hw.RuaClient(api, bearer_token=hw.access_token(api)) as client:
        robot = await client.state()
        if robot.joint_names != list(hw.HOME_RADIANS) or robot.surface_guard is None:
            raise RuntimeError("Check the SO-101 joint order and surface guard.")
        name = await client.resolve_arm_name(args.arm)
        arm = client.arm(name, required_cameras=(camera,))
        if args.sample:
            _, sample, _ = await observe(client, arm, camera, await arm.state())
            with args.sample.open("x") as stream:
                json.dump(sample, stream, allow_nan=False, indent=2)
            print("Saved measured joints and key features", args.sample)
        elif not args.execute:
            await align(client, arm, camera, views, False, args.openai_review)
        else:
            if await client.camera_names() != [camera]:
                raise RuntimeError("Expected only the assigned wrist camera.")
            record = (await client.get_server_capabilities()).recording_required
            async with client.session(record=record):
                await align(client, arm, camera, views, True, args.openai_review)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--sample", type=Path, help="Save a pose and detection, without moving")
    action.add_argument("--align", nargs=3, metavar=("REF", "PAN", "FLEX"), type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--openai-review", action="store_true",
                        help="One OpenAI review of numeric key features before alignment")
    parser.add_argument("--execute", action="store_true", help="Apply corrections, leave arm holding")
    args = parser.parse_args()
    if (args.execute or args.openai_review) and not args.align:
        parser.error("--execute and --openai-review require --align")
    asyncio.run(run(args))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, hw.CameraUnavailable,
            hw.HttpError) as exc:
        sys.exit(f"Alignment stopped. Check arm state locally. {exc}")
