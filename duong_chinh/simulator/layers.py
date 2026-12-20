"""Measure the current layers of the free Rubik's cube in its core frame."""

import itertools
import math

import numpy as np


def symmetries():
    """The 24 proper rotations that map a cube onto itself."""
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            matrix = np.eye(3)[list(order)] * signs
            if np.linalg.det(matrix) > 0:
                yield matrix


ROTATIONS = np.stack(list(symmetries()))


def residual(rotations):
    """Remove each cubelet's nearest valid quarter-turn orientation."""
    scores = rotations.reshape(-1, 9) @ ROTATIONS.reshape(-1, 9).T
    nearest = ROTATIONS[scores.argmax(axis=1)]
    return rotations @ nearest.transpose(0, 2, 1)


def twist(rotations, normal):
    # Signed twist about the face normal from the rotation's skew part.
    skew = rotations[:, [2, 0, 1], [1, 2, 0]] - rotations[:, [1, 2, 0], [2, 0, 1]]
    cosine = rotations.trace(axis1=1, axis2=2) - normal @ rotations @ normal
    return np.degrees(np.arctan2(skew @ normal, cosine))


class Layers:
    def __init__(self, model):
        self.core = model.body("core").id
        self.pieces = np.flatnonzero(model.body_parentid == self.core)
        self.names = np.array([model.body(i).name for i in self.pieces])

    def measure(self, data):
        core = data.body(self.core)
        frame = core.xmat.reshape(3, 3)
        local = frame.T @ data.xmat[self.pieces].reshape(-1, 3, 3)
        errors = residual(local)
        traces = errors.trace(axis1=1, axis2=2)
        self.piece_error = math.degrees(
            math.acos(np.clip((traces.min() - 1) / 2, -1, 1))
        )

        axis = int(np.argmax(abs(frame[2])))
        sign = 1 if frame[2, axis] >= 0 else -1
        normal = np.eye(3)[axis] * sign
        up = frame @ normal
        # Joint origins coincide at the core. Inertial centers follow the pieces.
        heights = (data.xipos[self.pieces] - core.xpos) @ up
        self.top = heights > 0.0095  # half of the 19 mm layer spacing
        self.face = None
        self.turn = None
        self.lower = np.array([0.0])
        if up[2] < math.cos(math.radians(40)) or self.top.sum() != 9:
            self.top[:] = False
            return
        self.face = ("+" if sign > 0 else "-") + "XYZ"[axis]
        # Use local +X for heading except when it is vertical.
        forward = -sign * frame[:, 2] if axis == 0 else frame[:, 0]
        heading = math.degrees(math.atan2(forward[1], forward[0]))
        drift = twist(errors[~self.top], normal)
        self.lower = heading + drift
        # The center hinge retains the signed angle through a 90 degree turn.
        # Compare the other eight pieces to that center even after earlier turns
        # have permuted them and changed their individual local axes.
        center = ("p" if sign > 0 else "n") + "XYZ"[axis]
        angle = math.degrees(data.joint(center).qpos[0])
        center_rotation = data.body(center).xmat.reshape(3, 3)
        relative = center_rotation.T @ data.xmat[self.pieces[self.top]].reshape(
            -1, 3, 3
        )
        angles = angle + twist(residual(relative), normal) - np.median(drift)
        self.turn = (float(angles.min()), float(angles.max()))
