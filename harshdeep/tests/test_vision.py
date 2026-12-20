import math
import unittest
from dataclasses import replace

try:
    import cv2
    import numpy as np
    from acoustic_robotics.vision import find_lock, insertion_heading_deg, stable_lock
except ImportError:  # vision extras are optional for the offline demo
    cv2 = None


def scene(heading_deg, slot=True):
    """Synthetic top view: red body, grey disc, dark slot offset towards heading."""
    frame = np.full((600, 600, 3), (70, 130, 180), np.uint8)
    center = (300, 300)
    cv2.ellipse(frame, center, (150, 85), heading_deg, 0, 360, (30, 20, 150), -1)
    cv2.circle(frame, center, 50, (140, 140, 135), -1)
    if slot:
        a = math.radians(heading_deg)
        mid = (300 + 9.5 * math.cos(a), 300 + 9.5 * math.sin(a))
        box = cv2.boxPoints((mid, (62, 14), heading_deg))
        cv2.fillPoly(frame, [np.round(box).astype(np.int32)], (20, 20, 20))
    return frame


@unittest.skipIf(cv2 is None, "opencv-python-headless not installed")
class VisionTest(unittest.TestCase):
    def test_heading_is_recovered_all_the_way_round(self):
        for heading in range(0, 360, 30):
            with self.subTest(heading=heading):
                pose = find_lock(scene(heading))
                self.assertIsNotNone(pose)
                error = (insertion_heading_deg(pose) - heading + 180) % 360 - 180
                self.assertLess(abs(error), 3)
                self.assertLess(math.dist(pose.center_px, (300, 300)), 4)

    def test_no_pose_without_lock_or_slot(self):
        self.assertIsNone(find_lock(np.zeros((480, 640, 3), np.uint8)))
        self.assertIsNone(find_lock(scene(0, slot=False)))

    def test_stable_lock_needs_agreeing_frames(self):
        pose = find_lock(scene(30))
        self.assertIsNotNone(stable_lock([pose] * 5))
        self.assertIsNone(stable_lock([pose] * 4))
        self.assertIsNone(stable_lock([pose, pose, None, pose, pose]))
        flipped = replace(pose, slot_offset=-pose.slot_offset)
        self.assertIsNone(stable_lock([pose, pose, pose, pose, flipped]))


if __name__ == "__main__":
    unittest.main()
