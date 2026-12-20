"""Offline visual feedback, calibration and disturbance tests."""
from pathlib import Path
import re
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import time

import numpy as np

from key_servo import KeyServo, check_view, from_views


def reference_views():
    ref = dict(arm="test", camera="test_wrist", image_size=[320, 240], jaw=.36,
               head=[146., 89.], angle=-10., length=81., width=56., q=[0.]*5)
    pan = dict(ref, head=[138., 89.], q=[.02, 0, 0, 0, 0])
    flex = dict(ref, head=[147., 84.], q=[0, 0, 0, .02, 0])
    return ref, pan, flex


class ServoTest(unittest.TestCase):
    def test_feedback_after_shift(self):
        servo = from_views(*reference_views())
        np.testing.assert_array_equal(servo.update([146, 89], 1, 1), [0, 0])
        head = np.array([154., 86.])
        for i in range(2, 10):
            step = servo.update(head, i, i+.1)
            if step is None:
                break
            self.assertLessEqual(np.linalg.norm(step), .009001)
            head += np.array([[-400, 50], [0, -250]]) @ step
        self.assertIsNone(step)
        self.assertLessEqual(np.linalg.norm(head-servo.target), 1.25)
        self.assertEqual(servo.stable, 2)

    def test_lost_or_stale_feedback(self):
        for point, stamp, now in [([146, 89], 1, 1), ([146, 89], 2, 2.6),
                                  ([146, 89], 3, 2), ([160, 88], 2, 2),
                                  ([float("nan"), 89], 2, 2)]:
            servo = from_views(*reference_views())
            servo.update([146, 89], 1, 1)
            with self.assertRaises(ValueError):
                servo.update(point, stamp, now)

    def test_wrong_view_and_singular_calibration(self):
        ref, pan, flex = reference_views()
        for changed in (dict(camera="other"), dict(image_size=[640, 480]), dict(jaw=.15),
                        dict(angle=12), dict(width=23), dict(q=[0, 0, .08, 0, 0])):
            with self.assertRaises(ValueError):
                check_view(ref, ref | changed)
        for bad in (pan, dict(flex, head=pan["head"])):
            with self.assertRaises(ValueError):
                from_views(ref, pan, bad)

    def test_no_progress_stops(self):
        for error in (2, 9):
            servo = KeyServo([0, 0], [[400, 0], [0, 400]])
            with self.assertRaisesRegex(ValueError, "budget|converge"):
                for t in range(12):
                    servo.update([error, 0], t, t)


ROOT = Path(__file__).resolve().parent


@unittest.skipUnless((ROOT / "rua/examples/mujoco_sim/.venv/bin/python").exists(),
                     "SO-101 simulator is not installed")
class SimulatedServoTest(unittest.TestCase):
    def test_shift_after_initial_frame(self):
        result = subprocess.run([ROOT / "key_pick_sim.py", "--servo", "--shift-mm", "7",
                                 "--angle-deg", "5"], text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        errors = [float(v) for v in re.findall(r"error ([0-9.]+) px", result.stdout)]
        self.assertGreater(errors[1], 5)
        self.assertLessEqual(max(errors[-2:]), 1.25)
        self.assertIn("WRIST_ALIGNED=1", result.stdout)
        self.assertIn("SIMULATED_PICKUP_VERIFIED=1", result.stdout)


class HardwareAdapterTest(unittest.IsolatedAsyncioTestCase):
    async def test_key_motion_during_remote_review_prevents_submission(self):
        try:
            import key_servo_hw as adapter
        except ModuleNotFoundError as exc:
            if exc.name == "hebbian_rua":
                self.skipTest("Run this test in the project simulator environment.")
            raise
        ref, pan, flex = reference_views()
        held = SimpleNamespace(measured_joints=ref["q"])
        arm = SimpleNamespace(name=ref["arm"], state=AsyncMock(return_value=held))
        changed = dict(ref, head=[153., 89.])
        frames = [(held, ref, 1.), (held, ref, 2.), (held, changed, time.time())]
        with (patch.object(adapter, "observe", AsyncMock(side_effect=frames)),
              patch.object(adapter, "timed_hold", AsyncMock(return_value=held)),
              patch.object(adapter, "check_hold"),
              patch.object(adapter.hw, "check_same_hold"),
              patch.object(adapter.hw, "wait_for_holding", AsyncMock(return_value=held)),
              patch.object(adapter.key_review, "review") as review,
              patch.object(adapter.hw, "execute_move") as submit):
            with self.assertRaisesRegex(ValueError, "Key moved during review"):
                await adapter.align(object(), arm, ref["camera"], [ref, pan, flex], True, True)
            review.assert_called_once()
            submit.assert_not_called()

    async def test_preview_and_closed_loop_without_hardware(self):
        try:
            import key_servo_hw as adapter
        except ModuleNotFoundError as exc:
            if exc.name == "hebbian_rua":
                self.skipTest("Run this test in the project simulator environment.")
            raise
        ref, pan, flex = reference_views()
        arm = SimpleNamespace(name=ref["arm"], state=AsyncMock())
        arm.state.return_value.commanded_joints = ref["q"]
        client = object()
        moves = []

        async def frame(client, arm, camera, held):
            q = held.commanded_joints
            head = [153-400*q[0]+50*q[3], 86-250*q[3]]
            return held, dict(ref, head=head, q=q), time.time()

        async def submit(arm, held, move, **kwargs):
            goal = np.asarray(move.goal.joints)
            self.assertLessEqual(np.linalg.norm(goal-held.commanded_joints), .009001)
            np.testing.assert_array_equal(goal[[1, 2, 4]], [0, 0, 0])
            moves.append(goal.tolist())
            return len(moves)

        async def complete(client, name, after):
            phase = SimpleNamespace(completion=SimpleNamespace(finished_unix_nano=len(moves)))
            return SimpleNamespace(commanded_joints=moves[-1], last_command=SimpleNamespace(phase=phase))

        with (patch.object(adapter, "observe", frame), patch.object(adapter, "check_hold"),
              patch.object(adapter, "timed_hold", AsyncMock(return_value=arm.state.return_value)),
              patch.object(adapter.hw, "execute_move", submit),
              patch.object(adapter.hw, "wait_for_holding", complete)):
            await adapter.align(client, arm, ref["camera"], [ref, pan, flex], False)
            self.assertEqual(moves, [])
            await adapter.align(client, arm, ref["camera"], [ref, pan, flex], True)
            self.assertEqual(len(moves), 2)


if __name__ == "__main__":
    unittest.main()
