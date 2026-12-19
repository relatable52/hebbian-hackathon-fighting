"""Grasp poses expressed in joint radians and normalized jaw openings."""

from dataclasses import dataclass

import numpy as np

Pose = tuple[float, ...]
REST = (0.0, -1.74, 1.57, 1.29, -1.55)
SIDE = (0.8, *REST[1:])
RAISED = (0.8, -0.45, 0.35, 0.5, 0.0)
HOME = (0.0, *RAISED[1:])


@dataclass(frozen=True)
class GraspPlan:
    approach: Pose
    aligned: Pose
    grasp: Pose
    opening: float
    closing: float


def top_layer(angle_deg: float) -> GraspPlan:
    # The geometric study operates on a private model, never the live plant.
    from reach import Study

    study = Study()
    if not np.allclose(study.center, [0.22, 0]) or abs(study.center_yaw) > 1e-6:
        raise RuntimeError("Expected the default fixture at (0.22, 0), yaw 0.")
    z = 0.150
    offset, grip = study.fit(z)

    angle = np.radians(angle_deg)
    study.layer(angle)

    def pose(height: float, clearance: float) -> Pose:
        q = study.place(
            z + height, offset + clearance, 0.55 * 1.5 if clearance else grip, angle
        )
        if clearance and min(study.gaps()) < 0.001:
            raise RuntimeError("Insufficient open-finger clearance")
        if not clearance and max(abs(study.gaps())) > 0.00005:
            raise RuntimeError("Both fingers must reach the rotated face")
        if np.any(q < study.limits[:, 0]) or np.any(q > study.limits[:, 1]):
            raise RuntimeError("Grasp pose exceeds joint limits")
        return tuple(q[:5])

    return GraspPlan(
        pose(0.025, 0.003), pose(0, 0.003), pose(0, 0), 0.55, (grip - 0.04) / 1.5
    )


def whole_cube() -> tuple[GraspPlan, Pose]:
    """Lower the fixed finger through the side opening to the middle row."""
    from reach import Study

    s = Study()
    if not np.allclose(s.center, [0.22, 0]) or abs(s.center_yaw) > 1e-6:
        raise RuntimeError("Expected the default fixture")
    z = 0.138
    off, grip = s.fit(z, whole=True)
    opening = 0.6

    def place(height: float, extra: float, g: float) -> Pose:
        q = s.place(z + height, off + extra, g)
        if np.any(q < s.limits[:, 0]) or np.any(q > s.limits[:, 1]):
            raise RuntimeError("Body grasp outside joint limits")
        for a, b in s.d.contact.geom:
            if (a in s.robot and b in s.holder) or (b in s.robot and a in s.holder):
                raise RuntimeError("Body grasp intersects fixture")
        return tuple(q[:5])

    for h in np.linspace(0.037, 0, 38):
        place(h, 0.003, opening * 1.5)
        if min(s.gaps(whole=True)) < 0.001:
            raise RuntimeError("Insufficient body grasp clearance")
    return GraspPlan(
        place(0.037, 0.003, opening * 1.5),
        place(0, 0.003, opening * 1.5),
        place(0, 0, grip),
        opening,
        (grip - 0.04) / 1.5,
    ), place(0.008, -0.003, grip)
