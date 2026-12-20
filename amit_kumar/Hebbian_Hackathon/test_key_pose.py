"""Offline regression tests for key_pose.py. Run with python3 -m unittest test_key_pose."""
import subprocess
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from key_calibrate import card
from key_pose import calibrated_pose, describe, detect, detect_wrist, plane_transform


def example(angle=0):
    image = np.full((400, 460, 3), 235, np.uint8)
    outline = np.array([[-30, -45], [30, -45], [30, -15], [180, -15],
                        [180, 15], [30, 15], [30, 45], [-30, 45]])
    theta = np.radians(angle)
    direction = np.array([np.cos(theta), np.sin(theta)])
    centre = [230, 200] - 65 * direction
    points = outline @ np.array([direction, [-direction[1], direction[0]]]) + centre
    cv.fillPoly(image, [points.round().astype(np.int32)], (50, 50, 50))
    return image, centre


class KeyTest(unittest.TestCase):
    def test_oblique_grey_wrist_view(self):
        image = np.full((240, 320, 3), 210, np.uint8)
        image[:166, 114:160] = [155, 140, 80]
        image[:166, 160:260] = [203, 195, 158]
        empty = image.copy()
        # Foreshortened blade, shadow on the table and a hole in the head.
        cv.rectangle(image, (78, 40), (112, 95), (120, 110, 95), -1)
        key = np.array([[132, 115], [135, 119], [155, 115], [163, 95], [212, 82],
                        [214, 75], [207, 67], [202, 70], [195, 65], [192, 72],
                        [182, 64], [176, 74], [166, 75], [159, 61], [140, 62], [132, 77]])
        cv.fillPoly(image, [key], (104, 101, 98))
        cv.circle(image, (140, 92), 5, (155, 140, 80), -1)
        fit, _ = detect_wrist(image)
        np.testing.assert_allclose(fit["head"], [147, 89], atol=3)
        np.testing.assert_allclose(fit["tip"], [214, 76], atol=3)
        self.assertTrue(146 < describe(fit)["pinch_candidate"][0] < 157)
        for invalid in (empty, image[:, :200], np.fliplr(image), np.vstack([image, image])):
            with self.assertRaises(ValueError):
                detect_wrist(invalid)

    def test_face_pinch_targets_the_centre(self):
        fit, _ = detect(example()[0])
        face = describe(fit)
        self.assertNotIn("jaw_edges", face)
        self.assertEqual(face["head_edges"], describe(fit, "edges")["jaw_edges"])
        np.testing.assert_allclose(face["head"], np.mean(face["head_edges"], axis=0), atol=0.01)

    def test_printable_target(self):
        marks = [(220, 220), (220, 20), (100, 20), (100, 220), (148, 164)]
        result = card((320, 240), (150, -30, 43), marks)
        self.assertEqual(result["check"], [148, 164, 178, 6])
        _, _, error = plane_transform((320, 240), result)
        self.assertLess(error, 0.001)
        result["check"][0] += 4
        with self.assertRaisesRegex(ValueError, "exceeds"):
            plane_transform((320, 240), result)

    def test_rotated_and_reversed(self):
        for angle in (0, 15, 45, 90, 125, 180, -70, -150):
            with self.subTest(angle=angle):
                image, centre = example(angle)
                fit, _ = detect(image)
                self.assertLess(np.linalg.norm(fit["head"] - centre), 4)
                self.assertAlmostEqual(fit["width"], 90, delta=2)
                error = (describe(fit)["head_to_tip_deg"] - angle + 180) % 360 - 180
                self.assertLess(abs(error), 1)
                blade = fit["tip"] - fit["head"]
                self.assertAlmostEqual(blade @ (fit["edges"][0] - fit["edges"][1]), 0)

    def test_empty_clipped_and_ambiguous(self):
        image, _ = example()
        for bad in (np.zeros_like(image), image[:, 160:], np.vstack([image, image])):
            with self.assertRaises(ValueError):
                detect(bad)
        fit, _ = detect(np.vstack([image, image]), [110, 525, 270, 150])
        np.testing.assert_allclose(fit["head"], [165, 600], atol=4)

    def test_plane(self):
        _, contour = detect(example()[0])
        # A rotated, scaled coordinate system. Image right maps to robot +Y.
        calibration = dict(image_size=[460, 400], key_top_z_mm=43,
                           points=[[90, 110, 270, -25], [390, 110, 270, 75],
                                   [390, 290, 210, 75], [90, 290, 210, -25]],
                           check=[165, 200, 240, 0])
        pose = calibrated_pose(contour, (460, 400), calibration)
        np.testing.assert_allclose(pose["head"], [240, 0], atol=1)
        self.assertAlmostEqual(pose["head_to_tip_deg"], 90, delta=1)
        self.assertAlmostEqual(pose["head_width"], 30, delta=1)
        self.assertEqual(pose["key_top_z_mm"], 43)
        for bad in (dict(image_size=[320, 240]), dict(check=[165, 200, 243, 0]),
                    dict(check=calibration["points"][0]), dict(key_top_z_mm=float("nan"))):
            with self.assertRaises(ValueError):
                calibrated_pose(contour, (460, 400), calibration | bad)
        with self.assertRaisesRegex(ValueError, "outside"):
            calibrated_pose(contour + [100, 0], (460, 400), calibration)


ROOT = Path(__file__).resolve().parent


@unittest.skipUnless((ROOT / "rua/examples/mujoco_sim/.venv/bin/python").exists(),
                     "The local SO-101 simulator is not installed.")
class SimulatedPinchTest(unittest.TestCase):
    def run_sim(self, *args):
        return subprocess.run([ROOT / "key_pick_sim.py", *args], text=True, capture_output=True, timeout=60)

    def test_grips_both_faces_after_a_shift_and_rotation(self):
        result = self.run_sim("--lateral-mm", "-8", "--angle-deg", "-10")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r"Slide under +contacts 0")
        self.assertRegex(result.stdout, r"Seat lower pad +contacts 1")
        self.assertRegex(result.stdout, r"Hold +contacts 2")
        self.assertIn("SIMULATED_PICKUP_VERIFIED=1", result.stdout)

    def test_original_gap_prevents_lifting(self):
        result = self.run_sim("--bare")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Both fingers must touch", result.stderr)
        self.assertNotIn("Test lift", result.stdout)


if __name__ == "__main__":
    unittest.main()
