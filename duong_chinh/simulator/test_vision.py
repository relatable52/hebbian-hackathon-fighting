"""Render actual cube stickers and check the RGB reader without a server."""

import unittest
from contextlib import closing

import mujoco as mj
import numpy as np
from layers import ROTATIONS
from run import build_scene

from vision import read_top, views


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = build_scene()

    def setUp(self):
        self.data = mj.MjData(self.model)

    def image(self):
        mj.mj_forward(self.model, self.data)
        with closing(views(self.model, self.data)) as frames:
            name, rgb = next(frames)
            self.assertEqual(name, "top")
            return rgb

    def rotate_layer(self, label, axis, angle):
        quat = np.zeros(4)
        quat[0] = np.cos(angle / 2)
        quat[axis + 1] = np.sin(angle / 2)
        for i in np.flatnonzero(self.model.body_parentid == self.model.body("core").id):
            name = self.model.body(i).name
            if label in name.split("_"):
                self.data.joint(name).qpos[:] = [angle] if name == label else quat

    def test_six_faces(self):
        for axis, colors in enumerate(
            [("red", "orange"), ("blue", "green"), ("white", "yellow")]
        ):
            for sign, color in zip((1, -1), colors, strict=True):
                frame = next(r for r in ROTATIONS if r[2, axis] == sign)
                mj.mju_mat2Quat(self.data.joint("base").qpos[3:], frame.ravel())
                with self.subTest(color=color):
                    self.assertEqual(read_top(self.image()), [[color] * 3] * 3)

    def test_mixed_face_and_obstruction(self):
        self.rotate_layer("pY", 1, np.pi / 2)
        rgb = self.image()
        self.assertEqual(read_top(rgb), [["orange"] * 3, ["white"] * 3, ["white"] * 3])
        rgb[210:270, 290:350] = 0
        self.assertIsNone(read_top(rgb))

    def test_partial_turn(self):
        self.rotate_layer("pZ", 2, np.pi / 4)
        self.assertIsNone(read_top(self.image()))

    def test_empty_fixture(self):
        self.data.joint("base").qpos[:2] = [0.32, 0.16]
        self.assertIsNone(read_top(self.image()))
