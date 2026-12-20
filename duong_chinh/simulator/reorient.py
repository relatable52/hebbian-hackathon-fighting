"""Offline quarter-turn study for a rigid grasp on the default workbench."""

import mujoco as mj
import numpy as np
from reach import Study

RISE = 0.040
HALF = 0.0285


def reseat(s, start, local, roll):
    """Solve both planar elbow branches for a horizontal, outward-pointing tool."""
    q = start.copy()
    q[0] = 0
    q[3] = -q[1] - q[2]
    s.set_arm(q)
    # At pan zero, measure the center offset from the planar wrist pivot.
    frame = s.d.xmat[s.m.jnt_bodyid[roll]].reshape(3, 3)
    center = s.d.xanchor[roll] + frame @ local
    radial = center[0] - s.d.xanchor[s.ids[3], 0]
    lateral = center[1] - s.base[1]
    dz = center[2] - s.d.xanchor[s.ids[3], 2]
    radius = np.sqrt(np.sum((s.center - s.base) ** 2) - lateral**2)
    q[0] = np.arctan2(lateral, radius) - np.arctan2(*(s.center - s.base)[::-1])
    u, v = np.array([radius - radial, 0.0305 - dz]) - s.shoulder
    a, b = s.lengths
    cosine = (u * u + v * v - a * a - b * b) / (2 * a * b)
    if abs(cosine) > 1:
        return "outside planar reach"
    results = []
    for bend in (np.arccos(cosine), -np.arccos(cosine)):
        q[1] = (
            s.neutral[0]
            - np.arctan2(v, u)
            - np.arctan2(b * np.sin(bend), a + b * np.cos(bend))
        )
        q[2] = bend + s.neutral[1] - s.neutral[0]
        q[3] = -q[1] - q[2]
        q[1:4] = (q[1:4] + np.pi) % (2 * np.pi) - np.pi
        s.set_arm(q)
        actual = s.d.xanchor[roll] + frame @ local
        np.testing.assert_allclose(actual, np.r_[s.center, 0.0305], atol=1e-5)
        violations = [
            f"{s.m.joint(i).name} {np.rad2deg(angle):.1f}°"
            for i, angle, (lo, hi) in zip(s.ids, q, s.limits, strict=True)
            if not lo <= angle <= hi
        ]
        results.append(", ".join(violations) or "within limits, check collisions")
    return " / ".join(results)


def sweep(s, start, joint, sign):
    """Carry the cube rigidly in the roll frame, including the off-axis grasp."""
    d = s.d
    roll = s.ids[4]
    s.set_arm(start)
    frame = d.xmat[s.m.jnt_bodyid[roll]].reshape(3, 3)
    initial = frame.copy()
    center = np.r_[s.center, 0.0305 + RISE]
    local = initial.T @ (center - d.xanchor[roll])
    rim = max(d.geom_xpos[i, 2] + s.m.geom_size[i, 2] for i in s.holder)
    clearance = np.inf
    cube = set(s.top + s.lower)
    for degrees in range(91):
        q = start.copy()
        q[joint] += sign * np.deg2rad(degrees)
        if not s.limits[joint, 0] <= q[joint] <= s.limits[joint, 1]:
            return f"joint limit after {degrees - 1}°"
        s.set_arm(q)
        rotation = frame @ initial.T
        xyz = d.xanchor[roll] + frame @ local
        base = d.joint("base").qpos
        base[:3] = xyz
        mj.mju_mat2Quat(base[3:], rotation.ravel())
        mj.mj_fwdPosition(s.m, d)
        # Conservative vertical clearance above the plane through the rim.
        clearance = min(clearance, xyz[2] - HALF * abs(rotation[2]).sum() - rim)
        for a, b in d.contact.geom:
            if a in cube and b in cube:
                continue
            if (a in cube and b in s.fingers) or (b in cube and a in s.fingers):
                continue
            if a in cube or b in cube or a in s.robot or b in s.robot:
                return f"collision at {degrees}° (geoms {a}, {b})"
    face = np.argmax(abs(rotation[2]))
    up = ("+" if rotation[2, face] > 0 else "-") + "XYZ"[face]
    error = np.rad2deg(np.arccos(np.clip(abs(rotation[2, face]), 0, 1)))
    extra = ""
    if joint == 3 and sign == -1:
        extra = "\n    Horizontal reseat, out-of-range joints by branch: " + reseat(
            s, start, local, roll
        )
    return (
        f"90° reached, up {up} (tilt {error:.2f}°), "
        f"center mm {np.round(xyz * 1000, 1)}, min rim margin {clearance * 1000:.1f} mm{extra}"
    )


def main():
    s = Study()
    offset, grip = s.fit(0.138, whole=True)
    for label, yaw in (("X", 0), ("Y", np.pi / 2)):
        print(f"{label} grasp, ideal rigid attachment, {RISE * 1000:.0f} mm lift")
        q = s.place(0.138 + RISE, offset, grip, yaw)
        if np.any((q < s.limits[:, 0]) | (q > s.limits[:, 1])):
            raise ValueError("Raised pose outside joint limits")
        for joint, name in ((4, "roll"), (3, "flex")):
            for sign in (1, -1):
                print(f"  {name} {90 * sign:+}°  {sweep(s, q, joint, sign)}")


if __name__ == "__main__":
    main()
