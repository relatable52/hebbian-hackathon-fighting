#!/usr/bin/env python3
"""Single supervised SO-101 key pickup on the taught 40 mm stand. Preview by default."""
import argparse
import asyncio
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / "rua/examples/mujoco_sim/.venv/bin/python"
if __name__ == "__main__" and Path(sys.prefix) != PYTHON.parent.parent and PYTHON.exists():
    os.execv(PYTHON, [str(PYTHON), "-u", __file__, *sys.argv[1:]])

import numpy as np
from PIL import Image

import key_servo_hw as vision
from key_servo import check_view, from_views
from key_servo_hw import hw
from hebbian_rua.client.contract.server_api import JobGripper

LOCAL = ROOT / "config/local_key_servo"
ARM, CAMERA = "host7-robot1-arm1", "host7_arm16_wrist"
REST = [-.05892331, -1.82683074, 1.56116019, .28649306, -.00274542]
APPROACH = ("start", "lower", "near", "300_40", "312_40", "323_40",
            "329_40", "329_43", "329_48", "329_53")
RISE = ("329_63", "329_73", "329_83", "329_93")
SIDE = {"start": (187, 34), "300_40": (215, 63), "329_53": (134, 75),
        "329_93": (95, 57)}
PINCH = APPROACH[-1]


def require(test, message):
    if not test:
        raise RuntimeError(message)


def xyz(s):
    return [p * 1000 for p in hw.relative_pose(s, s.tool)[0]]


def stamp(s):
    return int(s.sampled_unix_nano.root)


def open_jaw(s):
    return .31 < s.gripper_opening < .40


def registered(views, sample):
    """Image centering alone cannot authorize insertion at a different depth."""
    ref = views[0]
    check_view(ref, sample)
    servo = from_views(*views)
    error = servo.target - sample["head"]
    # Estimate the remaining offset to the original taught pose. Never
    # interpret wrist flex at observation as vertical travel at the key.
    offset = (np.subtract(sample["q"], ref["q"])[[0, 3]] + servo.inverse @ error)
    print("Registration offset rad", offset.round(5).tolist())
    return (np.linalg.norm(error) <= 1.25 and abs(offset[0]) <= .008
            and abs(offset[1]) <= .009 and abs(ref["angle"]-sample["angle"]) <= 3
            and all(abs(sample[k]/ref[k]-1) <= .055 for k in ("width", "length")))


def match(image, template, origin):
    """Normalized correlation over translations of a taught side view."""
    x, y = origin
    h, w = template.shape
    pad = 20
    roi = image[y-pad:y+h+pad, x-pad:x+w+pad]
    require(image.shape == (240, 320) and roi.shape == (h+2*pad, w+2*pad),
            "Invalid side view.")
    windows = np.lib.stride_tricks.sliding_window_view(roi, (h, w))
    patches = windows[:, :, ::3, ::3].astype(np.float32)
    patches -= patches.mean(axis=(-2, -1), keepdims=True)
    ref = template[::3, ::3].astype(np.float32)
    ref -= ref.mean()
    norms = np.linalg.norm(patches, axis=(-2, -1)) * np.linalg.norm(ref)
    scores = (patches * ref).sum(axis=(-2, -1)) / np.maximum(norms, 1.)
    j, i = np.unravel_index(scores.argmax(), scores.shape)
    return float(scores[j, i]), (int(i)-pad, int(j)-pad)


def contact(s, gap):
    result = s.last_command.phase.completion.gripper
    return (getattr(result, "kind", None) == "stopped_short"
            and .038 < gap < .077 and abs(s.gripper_opening-gap) < .012
            and math.dist(xyz(s), [329.23, 24.08, 52.87]) < 4.5)


def retained(s, gap):
    return .035 < s.gripper_opening < .078 and abs(s.gripper_opening-gap) < .016


async def stable(arm, after=0):
    """Bound the settling wait. Never retry a motion or clear a controller fault."""
    async with asyncio.timeout(6):
        while True:
            s = await arm.state()
            hw.check_state(s)
            hw.check_arm_joints(list(hw.HOME_RADIANS), s)
            require(s.arm == ARM and s.base_pose is None and not s.recovery_issue,
                    "Arm configuration changed.")
            ahead = (stamp(s) - time.time_ns()) / 1e9
            if 0 < ahead <= .05:
                await asyncio.sleep(ahead + .001)
            if (stamp(s) > after and 0 <= time.time_ns()-stamp(s) < 450_000_000
                    and len(s.measured_joint_velocities) == 5
                    and all(abs(x) < .025 for x in s.measured_joint_velocities)):
                return s
            await asyncio.sleep(.07)


async def fresh_frame(client, after):
    async with asyncio.timeout(3):
        while True:
            frame = await client.camera_jpeg(CAMERA)
            t = frame.captured_at_unix_ns
            if t and t > after and 0 <= time.time_ns()-t < 450_000_000:
                return frame
            await asyncio.sleep(.05)


def check_rest(s):
    require(s.mode == hw.ArmMode.disabled and math.dist(s.measured_joints, REST) < .035
            and .370 < s.gripper_opening < .40, "Check initial rest pose or finger opening.")


class Pickup:
    def __init__(self, client):
        self.client = client
        self.arm = client.arm(ARM, required_cameras=(CAMERA,))
        self.views = [json.loads((LOCAL / f"{n}.json").read_text()) for n in ("ref", "pan", "flex")]
        from_views(*self.views)
        ref = self.views[0]
        require((ref["arm"], ref["camera"]) == (ARM, CAMERA), "Different calibration.")
        self.path = json.loads((LOCAL / "pick.json").read_text())
        self.templates = {}
        for n in SIDE:
            with Image.open(LOCAL / f"{n}.png") as im:
                template = np.asarray(im.convert("L"))
            require(template.std() > 15, "Unusable side template.")
            self.templates[n] = template
        self.goals = {}
        self.at = "rest"

    async def prepare(self):
        robot = await self.client.state()
        [only] = robot.arms
        hw.check_arm_joints(robot.joint_names, only)
        require(robot.joint_names == list(hw.HOME_RADIANS) and robot.surface_guard
                and robot.surface_guard.surface_height_meters == 0 and only.arm == ARM
                and os.getenv("RUA_WRIST_CAMERA") == CAMERA
                and await self.client.camera_names() == [CAMERA], "Unexpected setup.")
        previous = await self.client.get_session()
        require(not previous or previous.phase.state == "ended", "Another session is active.")
        before = await stable(self.arm)
        check_rest(before)
        names = ("observe", "bridge", *APPROACH, *RISE)
        requests = []
        for n in names:
            t = self.path[n]
            if n in APPROACH + RISE:
                require(t["measured"]["at"] == n, "Missing measured waypoint.")
            pose = hw.PreviewPose(position=t["position"], max_joint_speed=.10,
                                  orientation=hw.QuaternionOrientation(quaternion=t["orientation"]))
            requests.append(hw.PosePreviewCandidate(id=str(hw.uuid4()), pose=pose))
        batch = await self.arm.preview_poses(requests)
        for n, req, answer in zip(names, requests, batch.results, strict=True):
            require(req.id == answer.id and not isinstance(answer.answer, hw.PreviewRefused),
                    "Preview refused at " + n)
            outcome = answer.answer.projection.outcome
            require(isinstance(outcome, hw.ProjectedPoseOutcome) and outcome.within_tolerance,
                    "IK projection failed at " + n)
            q = outcome.pose.joints
            t = self.path[n]
            require(math.dist(q, t["q"]) < .009 and math.dist(q, t.get("preview", q)) < .003,
                    "Preview differs from taught path at " + n)
            self.goals[n] = q
        after = time.time_ns()
        for _ in range(2):
            f = await fresh_frame(self.client, after)
            after = f.captured_at_unix_ns
            with Image.open(BytesIO(f.jpeg)) as im:
                require(im.size == (320, 240), "Unexpected wrist resolution.")
        self.s = await stable(self.arm, after)
        check_rest(self.s)
        require(self.s.revision == before.revision and
                math.dist(self.s.measured_joints, before.measured_joints) < .007,
                "Moved during preview.")
        print("Preview passed", len(self.goals), "poses and two fresh wrist frames. Arm disabled.")

    def verify(self, s):
        target = self.rest if self.at == "rest" else self.goals[self.at]
        require(s.mode == hw.ArmMode.holding and s.rest_pose
                and math.dist(s.rest_pose, self.rest) < .01
                and math.dist(s.measured_joints, target) < .056
                and s.gripper_opening is not None and -.02 < s.gripper_opening < .40,
                f"Unexpected hold at {self.at}.")

    async def recheck(self, after=0):
        v = await stable(self.arm, max(after, stamp(self.s)))
        self.verify(v)
        if self.at != "rest":
            hw.check_same_hold(self.s, v)
        require(v.revision == self.s.revision and math.dist(v.measured_joints, self.s.measured_joints) < .011
                and abs(v.gripper_opening-self.s.gripper_opening) < .012, "Hold changed.")
        self.s = v

    def near(self):
        t = self.path[self.at]["measured"]
        return math.dist(t["xyz"], xyz(self.s)) < 4.6 and math.dist(t["q"], self.s.measured_joints) < .025

    async def side_check(self):
        # The elevated grey-key detector cannot handle an edge-on key.
        # Compare two separate wrist exposures to the stored key crop here.
        offsets = []
        for _ in range(2):
            await self.recheck()
            f = await fresh_frame(self.client, stamp(self.s))
            with Image.open(BytesIO(f.jpeg)) as im:
                score, delta = match(np.asarray(im.convert("L")), self.templates[self.at], SIDE[self.at])
            await self.recheck(f.captured_at_unix_ns)
            print("Wrist", self.at, "correlation", round(score, 3), "offset px", delta)
            if (not 0 <= time.time_ns()-f.captured_at_unix_ns <= 500_000_000
                    or score < .72 or abs(delta[0]) > 16 or abs(delta[1]) > 14):
                return False
            offsets.append(delta)
        return math.dist(*offsets) <= 3

    async def issue(self, target, command, purpose):
        await self.recheck()
        print("Request", purpose)
        finish = await hw.execute_move(self.arm, self.s, command, purpose=purpose)
        gate = finish + hw.SETTLE_NS
        await hw.wait_for_holding(self.client, ARM, gate)
        self.s = await stable(self.arm, gate)
        self.at = target
        self.verify(self.s)
        record = self.s.last_command
        require(record and isinstance(record.phase, hw.FinishedCommand)
                and record.phase.completion.outcome == hw.KnownCommandOutcome.completed
                and int(record.phase.completion.finished_unix_nano) == finish,
                "Command completion mismatch.")
        if isinstance(command, hw.JobMove):
            rec = record.command
            require(isinstance(rec, hw.RecordedMove) and not rec.pose_limited and not rec.path_limited
                    and math.dist(rec.destination_joints, self.goals[target]) < .0001
                    and rec.destination_joints == self.s.commanded_joints, "Unexpected path.")
        print("Measured", target, [round(v, 2) for v in xyz(self.s)],
              "mm, opening", round(self.s.gripper_opening, 4))

    async def move(self, n):
        if n in ("observe", "bridge", "start") and self.at != "lower":
            speed, seconds = .1, {"observe": 15., "bridge": 15., "start": 22.}[n]
        elif {self.at, n} == {"start", "lower"}:
            speed, seconds = .055, 7.
        else:
            speed = .032
            distance = max(abs(x-y) for x, y in zip(self.goals[n], self.goals[self.at]))
            seconds = max(2.2, 1.35 * distance / speed)
        cmd = hw.JobMove(goal=hw.JobJointsGoal(joints=self.goals[n]),
                         max_joint_speed=speed, at_seconds=seconds)
        await self.issue(n, cmd, "Supervised key " + n)

    async def jaw(self, gap):
        require(self.at == PINCH, "Jaw operation outside the placement pose.")
        await self.issue(self.at, JobGripper(gripper_opening=gap, max_joint_speed=.14),
                         "Grip key head" if gap == 0 else "Release at original stand")
        print("Jaw outcome", self.s.last_command.phase.completion.gripper)

    async def pinch_lift(self):
        x, y, z = xyz(self.s)
        if not (self.near() and open_jaw(self.s) and 324 < x < 331 and 21 < y < 27 and 45 < z < 51):
            print("Pinch pose changed. Skipping closure.")
            return False
        await self.jaw(0.)
        gap = self.s.gripper_opening
        await asyncio.sleep(.7)
        await self.recheck()
        raised = []
        verified = False
        if contact(self.s, gap):
            initial_z = xyz(self.s)[2]
            for n in RISE:
                if not retained(self.s, gap):
                    break
                await self.move(n)
                raised.append(n)
                if len(raised) == 1:
                    await asyncio.sleep(.7)
                    await self.recheck()
                print("Tool rise mm", round(xyz(self.s)[2]-initial_z, 2))
                if not self.near() or not retained(self.s, gap):
                    break
            else:
                await asyncio.sleep(2.)
                await self.recheck()
                visible = await self.side_check()
                dz = xyz(self.s)[2]-initial_z
                verified = visible and self.near() and retained(self.s, gap) and dz >= 25
                print("Peak tool rise mm", round(dz, 2), "opening", self.s.gripper_opening,
                      "wrist match", visible)
            if raised:
                for n in reversed([PINCH] + raised[:-1]):
                    await self.move(n)
        else:
            print("Contact differs from the taught grasp. Skipping lift.")
        require(math.dist(xyz(self.s), [328.43, 23.57, 53.40]) < 6.5, "Check release pose.")
        await self.jaw(.36)
        await asyncio.sleep(.55)
        await self.recheck()
        require(open_jaw(self.s), "Release not confirmed.")
        print("Released on stand.")
        return verified

    async def approach(self):
        visited = []
        completed = False
        for n in APPROACH:
            await self.move(n)
            visited.append(n)
            require(open_jaw(self.s), "Jaw changed during approach.")
            if not self.near() or (n in SIDE and not await self.side_check()) or not self.near():
                print("Approach mismatch at", n, "withdrawing without closure.")
                break
        else:
            completed = await self.pinch_lift()
        require(open_jaw(self.s), "Closed jaw before withdrawal.")
        print("Withdrawing.")
        for n in reversed(visited[:-1]):
            if n == "near" and self.at == "300_40":
                continue  # Follow the taught withdrawal.
            await self.move(n)
            require(open_jaw(self.s), "Jaw changed during withdrawal.")
        return completed

    async def shutdown(self):
        await self.recheck()
        require(open_jaw(self.s), "Check open jaw before return.")
        if self.at == "start":
            require(math.dist(xyz(self.s), [280, 18.6, 51.7]) < 8, "Check return position.")
        else:
            require(self.at == "observe", "Cannot return through the key.")
            vision.check_hold(self.s, self.arm)
        print("Normal return to saved rest.")
        result = await self.arm.disable(expected_revision=self.s.revision)
        require(result.completed, "Return to rest did not complete.")
        await asyncio.sleep(.7)
        for _ in range(2):
            self.s = await stable(self.arm, stamp(self.s))
            require(self.s.mode == hw.ArmMode.disabled
                    and math.dist(self.s.measured_joints, self.rest) < .035, "Check final position.")
        print("ARM_DISABLED=1", "rest joints", self.s.measured_joints)

    async def execute(self, review):
        async with self.client.session(record=True) as session:
            require(sorted((d.kind, d.name) for d in session.devices) ==
                    [("arm", ARM), ("camera", CAMERA)], "Device assignment changed.")
            # Check a continuous interval before enabling. A single fresh
            # sample after a network gap is insufficient.
            print("Checking controller feedback with torque off.")
            v = await stable(self.arm, stamp(self.s))
            start = time.monotonic()
            deadline = start + 35
            while True:
                check_rest(v)
                require(v.revision == self.s.revision and math.dist(v.measured_joints, self.s.measured_joints)
                        < .007, "Rest changed.")
                if time.monotonic() - start >= 8:
                    break
                require(time.monotonic() < deadline, "No continuous fresh telemetry at rest.")
                await asyncio.sleep(.07)
                nxt = await stable(self.arm, stamp(v))
                if stamp(nxt)-stamp(v) >= 500_000_000:
                    print("Telemetry gap at rest, restarting eight-second check.")
                    start = time.monotonic()
                v = nxt
            self.rest = v.measured_joints
            print("Enabling for one supervised pass.")
            reply = await self.arm.enable(expected_revision=v.revision)
            require(reply.completed, "Enable failed.")
            await hw.wait_for_holding(self.client, ARM)
            await asyncio.sleep(.5)
            self.s = await stable(self.arm)
            self.verify(self.s)
            require(open_jaw(self.s), "Unexpected fingers at rest.")
            await self.move("observe")
            vision.check_hold(self.s, self.arm)
            try:
                self.s, sample = await vision.align(self.client, self.arm, CAMERA, self.views, True, review)
                self.verify(self.s)
                require(registered(self.views, sample), "Aligned outside the taught pickup region.")
            except (ValueError, RuntimeError, OSError, hw.CameraUnavailable):
                # Only an unchanged, verified high hold may return on rejection.
                await self.shutdown()
                raise
            await self.move("bridge")
            require(open_jaw(self.s), "Check fingers at bridge.")
            result = await self.approach()
            await self.shutdown()
            return result


async def run(args):
    hw.load_environment(ROOT / ".env")
    if args.openai_review:
        vision.key_review.require_key()
    if args.execute:
        vision.start_detector()
    api = os.getenv("RUA_API_URL")
    async with hw.RuaClient(api, bearer_token=hw.access_token(api)) as client:
        cycle = Pickup(client)
        await cycle.prepare()
        if args.execute:
            completed = await cycle.execute(args.openai_review)
            print("PINCH_LIFT_CHECKS_PASSED=" + str(int(completed)))
            return completed
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Enable for one supervised pickup and return")
    parser.add_argument("--openai-review", action="store_true", help="One live numerical review before alignment")
    args = parser.parse_args()
    if args.openai_review and not args.execute:
        parser.error("--openai-review requires --execute")
    try:
        if not asyncio.run(run(args)):
            sys.exit(2)
    except (RuntimeError, OSError, ValueError, hw.HttpError, hw.CameraUnavailable) as exc:
        sys.exit(f"Pickup stopped. Check arm state locally. {exc}")
