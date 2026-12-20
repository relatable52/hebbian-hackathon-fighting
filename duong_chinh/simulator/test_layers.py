"""Exercise the real MuJoCo cube joints without starting a server."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from feedback import Feedback
from layers import ROTATIONS, Layers
from run import build_scene

from controller.observations import Contact, CubeState


class LayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = build_scene()

    def setUp(self):
        self.d = mj.MjData(self.model)
        self.layers = Layers(self.model)
        mj.mj_forward(self.model, self.d)

    def orient(self, frame):
        mj.mju_mat2Quat(
            self.d.joint("base").qpos[3:],
            np.ascontiguousarray(frame, dtype=float).ravel(),
        )
        mj.mj_forward(self.model, self.d)
        self.layers.measure(self.d)

    def test_all_24_orientations(self):
        faces = set()
        for frame in ROTATIONS:
            self.orient(frame)
            layer = self.layers
            faces.add(layer.face)
            label = ("p" if layer.face[0] == "+" else "n") + layer.face[1]
            expected = [label in name.split("_") for name in layer.names]
            np.testing.assert_array_equal(layer.top, expected)
            np.testing.assert_allclose(layer.turn, 0, atol=1e-6)
            self.assertLess(layer.piece_error, 1e-5)
        self.assertEqual(faces, {"+X", "-X", "+Y", "-Y", "+Z", "-Z"})

    def test_signed_turn_on_each_face(self):
        for frame in ROTATIONS:
            mj.mj_resetData(self.model, self.d)
            self.orient(frame)
            angle = math.radians(-37)
            rotation = np.r_[math.cos(angle / 2), frame[2] * math.sin(angle / 2)]
            for name in self.layers.names[self.layers.top]:
                q = self.d.joint(name).qpos
                q[:] = [angle] if len(q) == 1 else rotation
            self.orient(frame)
            np.testing.assert_allclose(self.layers.turn, -37, atol=1e-6)
            self.assertAlmostEqual(self.layers.piece_error, 37)

    def test_turn_roll_and_turn_again(self):
        # +90 around Z moves the -Y edge onto +X.
        for name in self.layers.names:
            if "pZ" in name.split("_"):
                self.d.joint(name).qpos[:] = (
                    [np.pi / 2]
                    if name == "pZ"
                    else [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
                )
        self.orient(np.eye(3))
        np.testing.assert_allclose(self.layers.turn, 90, atol=1e-6)
        frame = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        self.orient(frame)
        self.assertEqual(self.layers.face, "+X")
        self.assertLess(self.layers.piece_error, 1e-5)
        np.testing.assert_allclose(self.layers.turn, 0, atol=1e-6)
        names = self.layers.names[self.layers.top]
        self.assertIn("nY_pZ", names)
        self.assertNotIn("pX_pZ", names)
        for name in names:
            q = self.d.joint(name).qpos
            if name == "pX":
                q[0] = -np.pi / 4
            else:
                mj.mju_mulQuat(
                    q,
                    np.array([math.cos(np.pi / 8), -math.sin(np.pi / 8), 0, 0]),
                    q.copy(),
                )
        mj.mj_forward(self.model, self.d)
        with TemporaryDirectory() as tmp:
            feedback = Feedback(self.model, self.d, Path(tmp))
            feedback()
            cube = CubeState.model_validate_json(feedback.path.read_bytes())
        self.assertEqual(cube.top_face, "+X")
        self.assertAlmostEqual(cube.relative_angle, -45)
        self.assertAlmostEqual(cube.lower_yaw_deg, 0)
        self.assertAlmostEqual(cube.piece_error_deg, 45)
        cube.contacts = [
            Contact(finger="arm_fixed_finger", piece="nY_pZ", normal_newtons=1),
            Contact(finger="arm_moving_finger", piece="pX", normal_newtons=1),
        ]
        self.assertTrue(cube.top_grasp)
        cube.contacts[0].piece = "pX_pZ"
        self.assertFalse(cube.top_grasp)
        self.assertTrue(cube.body_grasp)

    def test_edge_on_has_no_top(self):
        v = math.sqrt(0.5)
        self.orient([[v, 0, -v], [0, 1, 0], [v, 0, v]])
        self.assertIsNone(self.layers.face)
        self.assertIsNone(self.layers.turn)
        self.assertFalse(self.layers.top.any())

    def test_skill_baseline_resets_history_without_moving_cube(self):
        with TemporaryDirectory() as tmp:
            feedback = Feedback(self.model, self.d, Path(tmp))
            feedback()
            feedback.fixture_hit = feedback.unwanted = True
            feedback.touched.add("arm_fixed_finger")
            feedback.table_contact_steps = 99
            feedback.peak_yaw = 90
            feedback.peak_shift = 40
            self.d.joint("base").qpos[0] += 0.001
            self.orient([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
            q = self.d.qpos.copy()
            feedback.request.write_text("first")
            feedback()
            cube = CubeState.model_validate_json(feedback.path.read_bytes())
            np.testing.assert_array_equal(self.d.qpos, q)
            self.assertEqual(cube.skill_id, "first")
            self.assertEqual(cube.top_face, "+X")
            self.assertFalse(cube.unwanted or cube.fixture_hit or cube.touched)
            self.assertEqual(
                (cube.shift, cube.lower, cube.table_contact_steps), (0, 0, 0)
            )
            self.d.joint("base").qpos[0] += 0.003
            self.orient([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
            self.d.time += 0.1
            feedback()
            cube = CubeState.model_validate_json(feedback.path.read_bytes())
            self.assertAlmostEqual(cube.shift, 3)
            feedback.request.write_text("second")
            feedback()
            cube = CubeState.model_validate_json(feedback.path.read_bytes())
            self.assertEqual(cube.skill_id, "second")
            self.assertEqual(cube.shift, 0)

    def test_manual_reset_preserves_arm_and_turns(self):
        from reset_cube import place_cube

        data = self.d
        for name in self.layers.names:
            if "pZ" in name.split("_"):
                data.joint(name).qpos[:] = (
                    [np.pi / 2] if name == "pZ" else [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
                )
        data.joint("base").qpos[:3] = [0.32, 0.16, 0.04]
        self.orient([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        data.joint("base").qvel[:] = 1
        q = data.qpos.copy()
        ctrl = data.ctrl.copy()
        place_cube(self.model, data)
        base = self.model.joint("base").qposadr[0]
        q[base : base + 3] = [0.22, 0, 0.03055]
        np.testing.assert_allclose(data.qpos, q, atol=1e-10)
        np.testing.assert_array_equal(data.ctrl, ctrl)
        np.testing.assert_array_equal(data.joint("base").qvel, 0)
        place_cube(self.model, data, solved=True)
        np.testing.assert_allclose(
            data.joint("base").qpos, [0.22, 0, 0.03055, 1, 0, 0, 0]
        )
        self.assertEqual(data.joint("pZ").qpos[0], 0)

    def test_blocked_manual_reset_leaves_cube_alone(self):
        from reset_cube import place_cube

        from controller.kinematics import whole_cube

        plan, _ = whole_cube("x")
        data = self.d
        data.joint("base").qpos[:3] = [0.32, 0.16, 0.04]
        for name, angle in zip(
            ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"),
            plan.grasp,
            strict=True,
        ):
            data.joint("arm_" + name).qpos[0] = angle
        data.joint("arm_gripper").qpos[0] = 0.65
        mj.mj_forward(self.model, data)
        before = data.qpos.copy()
        with self.assertRaisesRegex(RuntimeError, "blocks"):
            place_cube(self.model, data)
        np.testing.assert_array_equal(data.qpos, before)
