"""Image-based SO-101 alignment. All image distances use pixels, joints use radians."""
import math

import numpy as np


class KeyServo:
    """Locally invert the measured image motion of shoulder pan and wrist flex."""

    def __init__(self, target, jacobian, *, scale=1.0):
        self.target = np.asarray(target, dtype=float)
        j = np.asarray(jacobian, dtype=float)
        if (self.target.shape != (2,) or j.shape != (2, 2) or scale <= 0
                or not np.isfinite(self.target).all() or not np.isfinite(j).all()
                or np.linalg.cond(j) > 12 or np.linalg.svd(j, compute_uv=False).min() < 50*scale):
            raise ValueError("Invalid or poorly conditioned wrist calibration.")
        self.inverse = np.linalg.inv(j)
        self.scale = scale
        self.last_stamp = None
        self.previous = None
        self.travel = 0.
        self.stable = self.frames = 0

    def update(self, head, stamp, now, *, can_finish=True):
        """Return joint increments, or None after two fresh in-tolerance detections."""
        if (not 0 <= now-stamp <= 0.5
                or (self.last_stamp is not None and stamp <= self.last_stamp)):
            raise ValueError("Stale or repeated wrist frame.")
        self.last_stamp = stamp
        self.frames += 1
        if self.frames > 10:
            raise ValueError("Wrist alignment did not converge.")
        point = np.asarray(head, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("Invalid key head.")
        error = self.target - point
        distance = float(np.linalg.norm(error)) / self.scale
        if distance > 14 or (self.previous is not None
                             and np.linalg.norm(point-self.previous) > 12*self.scale):
            raise ValueError("Key moved outside the local tracking window.")
        self.previous = point
        if distance <= 1.25:
            self.stable = self.stable + 1 if can_finish else 0
            return None if self.stable >= 2 else np.zeros(2)
        self.stable = 0
        step = 0.75 * (self.inverse @ error)
        step *= min(1., 0.009 / np.linalg.norm(step))
        self.travel += math.hypot(*step)
        if self.travel > 0.045:
            raise ValueError("Wrist alignment exceeded the correction budget.")
        return step


def check_view(reference, sample):
    """Reject a different arm, camera, observation pose or key silhouette."""
    if any(reference[k] != sample[k] for k in ("arm", "camera", "image_size")):
        raise ValueError("Camera, resolution or arm changed.")
    if reference["image_size"] != [320, 240]:
        raise ValueError("The grey wrist detector requires 320 x 240 frames.")
    for view in (reference, sample):
        if (len(view["q"]) != 5 or not np.isfinite(view["q"]).all()
                or not np.isfinite(view["jaw"]) or not 0.1 < view["jaw"] <= 1
                or not 0 <= view["head"][0] < 320 or not 0 <= view["head"][1] < 240
                or not -21 <= view["angle"] <= 21):
            raise ValueError("Invalid wrist reference.")
    dq = np.asarray(sample["q"]) - reference["q"]
    if (np.linalg.norm(dq[[0, 3]]) > 0.035 or np.max(np.abs(dq[[1, 2, 4]])) > 0.005
            or abs(reference["jaw"] - sample["jaw"]) > 0.015):
        raise ValueError("Outside the calibrated observation pose.")
    if (abs(sample["angle"] - reference["angle"]) > 8 or
            any(not (reference[k] > 0 and 0.88 <= sample[k]/reference[k] <= 1.12)
                for k in ("width", "length"))):
        raise ValueError("Key angle or apparent size changed too far.")


def from_views(reference, pan, flex):
    """Fit the local image Jacobian using three stationary views of one fixed key."""
    for sample in (reference, pan, flex):
        check_view(reference, sample)
    dq = (np.array([pan["q"], flex["q"]]) - reference["q"])[:, [0, 3]]
    dp = np.array([pan["head"], flex["head"]]) - reference["head"]
    if (np.linalg.cond(dq) > 5 or min(np.linalg.norm(dq, axis=1)) < 0.008
            or min(np.linalg.norm(dp, axis=1)) < 3):
        raise ValueError("Use independent, measurable pan and flex offsets.")
    return KeyServo(reference["head"], np.linalg.solve(dq, dp).T)
