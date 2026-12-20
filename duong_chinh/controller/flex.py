"""Test wrist flex under load, ending in midair without opening the jaws."""

import math
import os
import time

from .motion import healthy


def face_error(quat, target):
    w, x, y, z = quat
    up = (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
    cosine = up[0] if not target else (-up[1] if target > 0 else up[1])
    return math.degrees(math.acos(max(-1, min(1, cosine))))


async def flex_trial(motion, high, start, target):
    face = "+X" if not target else ("-Y" if target > 0 else "+Y")
    stops = (90,) if os.getenv("FLEX_CONTINUOUS") == "1" else (15, 30, 45, 60, 75, 90)
    for deg in stops:
        pose = list(high)
        pose[3] -= math.radians(deg)
        obs = (await motion.move(f"Flex {deg}", tuple(pose), 0.6)).observation
        t = obs.cube.simulation_seconds
        while True:
            healthy(obs)
            c = obs.cube
            # Keep the original seam reference while the held cube rolls.
            held = start.holds_body(c.contacts)
            error = face_error(c.quaternion_wxyz, target)
            slip = math.dist(start.center_in_finger_mm, c.center_in_finger_mm)
            print(
                f"{face} from vertical {error:.1f} deg, slip {slip:.2f} mm, piece error {c.piece_error_deg:.2f} deg, grasp {held}, clearance {c.rim_clearance_mm:.1f} mm",
                flush=True,
            )
            if (
                not held
                or c.supported
                or c.fixture_hit
                or c.warnings
                or c.rim_clearance_mm <= 0
                or c.piece_error_deg > 5
                or slip > 10
            ):
                raise RuntimeError("Flex check failed. Restart simulation.")
            if deg < 90 or c.simulation_seconds - t >= 1:
                break
            obs = await motion.observe.read(after=time.time())
    if error > 10:
        raise RuntimeError("Face outside 10 degree tolerance")
    print(f"PASS: {face} up after one second")
