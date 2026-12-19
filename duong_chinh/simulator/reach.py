"""Offline vertical-grasp inverse kinematics for the SO-101 workbench."""

import argparse
import math

import mujoco as mj
import numpy as np
from run import build_scene


def rotate(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class Study:
    def __init__(self, config=None):
        m, d = build_scene(config)
        self.m, self.d = m, d
        self.center = d.body("core").xpos[:2].copy()
        self.center_yaw = math.atan2(*d.body("core").xmat[[3, 0]])
        d.joint("base").qpos[2] = 0.0305
        self.ids = [
            m.joint("arm_" + n).id
            for n in (
                "shoulder_pan",
                "shoulder_lift",
                "elbow_flex",
                "wrist_flex",
                "wrist_roll",
                "gripper",
            )
        ]
        self.q = m.jnt_qposadr[self.ids]
        self.limits = m.jnt_range[self.ids].copy()
        self.limits[-1] = [0, 1.5]
        self.set_arm(np.zeros(6))
        pan, lift, elbow, wrist, roll, _ = d.xanchor[self.ids]
        self.base = pan[:2].copy()
        self.shoulder = lift[[0, 2]] - [pan[0], 0]
        self.lateral = roll[1] - pan[1]
        self.tool = np.linalg.norm((roll - wrist)[[0, 2]])
        links = np.diff([lift, elbow, wrist], axis=0)[:, [0, 2]]
        self.lengths = np.linalg.norm(links, axis=1)
        self.neutral = np.arctan2(links[:, 1], links[:, 0])
        self.bias = math.atan2(-d.xaxis[self.ids[-1], 2], -d.xaxis[self.ids[-1], 1])
        self.fingers = [
            next(
                i
                for i in range(m.ngeom)
                if m.geom_dataid[i] == m.mesh("arm_" + name + "_finger").id
                and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
            )
            for name in ("fixed", "moving")
        ]
        self.robot = {
            i for i, b in enumerate(m.geom_bodyid) if m.body(b).name.startswith("arm_")
        }
        self.holder = [
            i
            for i, b in enumerate(m.geom_bodyid)
            if m.body(b).name == "fixture" and m.geom_contype[i]
        ]
        self.lower = [
            i
            for i, b in enumerate(m.geom_bodyid)
            if m.body_parentid[b] == m.body("core").id and "pZ" not in m.body(b).name
        ]
        self.top = [i for i, b in enumerate(m.geom_bodyid) if "pZ" in m.body(b).name]

    def set_arm(self, q):
        self.d.qpos[self.q] = q
        mj.mj_fwdPosition(self.m, self.d)

    def ik(self, xy, z, angle, grip):
        # Solve the pan offset, then the two planar links with the roll axis vertical.
        x, y = xy - self.base
        if math.hypot(x, y) <= abs(self.lateral):
            raise ValueError("Wrist inside pan offset")
        radius = math.sqrt(x * x + y * y - self.lateral**2)
        pan = math.atan2(self.lateral, radius) - math.atan2(y, x)
        u, v = np.array([radius, z + self.tool]) - self.shoulder
        a, b = self.lengths
        cosine = (u * u + v * v - a * a - b * b) / (2 * a * b)
        if abs(cosine) > 1:
            raise ValueError("Outside planar reach")
        bend = math.acos(cosine)
        lift = (
            self.neutral[0]
            - math.atan2(v, u)
            - math.atan2(b * math.sin(bend), a + b * math.cos(bend))
        )
        elbow = bend + self.neutral[1] - self.neutral[0]
        roll = math.remainder(angle + pan + self.bias, math.tau)
        return np.array([pan, lift, elbow, math.pi / 2 - lift - elbow, roll, grip])

    def gaps(self, *, whole=False):
        return np.array(
            [
                min(
                    mj.mj_geomDistance(self.m, self.d, f, i, 0.08, None)
                    for i in (self.top + self.lower if whole else self.top)
                )
                for f in self.fingers
            ]
        )

    def place(self, z, offset, grip, angle=0):
        # Finger mesh midplane sits about 0.9 mm off the roll axis laterally.
        xy = self.center + rotate(angle) @ np.array([-offset, -0.0009])
        q = self.ik(xy, z, angle, grip)
        self.set_arm(q)
        return q

    def layer(self, turn):
        # A hypothetical rigid layer rotation for geometric checks only.
        for i in self.top:
            name = self.m.body(self.m.geom_bodyid[i]).name
            self.d.joint(name).qpos[:] = (
                [turn]
                if name == "pZ"
                else [math.cos(turn / 2), 0, 0, math.sin(turn / 2)]
            )

    def fit(self, z, *, whole=False):
        # Move the wrist to fit the fixed finger first. Then solve the
        # moving finger's hinge angle by bisecting its signed mesh distance.
        self.layer(0)
        offset = 0.023
        for _ in range(3):
            self.place(z, offset, 0.8, self.center_yaw)
            offset -= self.gaps(whole=whole)[0]
        lo, hi = 0.5, 0.85
        for _ in range(18):
            grip = (lo + hi) / 2
            self.place(z, offset, grip, self.center_yaw)
            if self.gaps(whole=whole)[1] < 0:
                lo = grip
            else:
                hi = grip
        if max(abs(self.gaps(whole=whole))) > 0.00005:
            raise ValueError("Could not fit both fingers onto the cube")
        return offset, grip

    def check(self, direction, z=0.150, verbose=True):
        offset, grip = self.fit(z)
        margin = math.inf
        clearance = [math.inf, math.inf]
        roll = []
        previous = None
        # Descend 25 mm with 3 mm extra fixed-side clearance, close, turn,
        # then open and retract along the rotated grasp axis.
        approach = [(h, 0.003, 0.80) for h in np.linspace(0.025, 0, 26)]
        approach.extend(
            (0, 0.003 * t, grip + (0.80 - grip) * t) for t in np.linspace(1, 0, 21)
        )
        end = direction * math.pi / 2
        path = [(0, *p) for p in approach]
        path.extend((turn, 0, 0, grip) for turn in np.linspace(0, end, 91))
        path.extend((end, *p) for p in reversed(approach))
        for turn, h, extra, g in path:
            self.layer(turn)
            q = self.place(z + h, offset + extra, g, self.center_yaw + turn)
            spare = np.minimum(q - self.limits[:, 0], self.limits[:, 1] - q)
            if min(spare) < 0:
                raise ValueError(
                    f"{self.m.joint(self.ids[np.argmin(spare)]).name} outside limits"
                )
            if previous is not None and max(abs(previous - q)) > 0.1:
                raise ValueError("Discontinuous joint solution")
            previous = q
            roll.append(q[4])
            margin = min(margin, min(spare))
            if not extra and not h and max(abs(self.gaps())) > 0.00005:
                raise ValueError("Lost top-layer contact")
            for c in self.d.contact:
                a, b = c.geom
                if b in self.robot:
                    a, b = b, a
                if a in self.robot and not (
                    a in self.fingers and b in self.top and c.dist >= -0.00005
                ):
                    raise ValueError(
                        f"Collision: {self.m.body(self.m.geom_bodyid[a]).name} with {self.m.body(self.m.geom_bodyid[b]).name}"
                    )
            for j, group in enumerate([self.holder, self.lower]):
                clearance[j] = min(
                    clearance[j],
                    min(
                        mj.mj_geomDistance(self.m, self.d, f, i, 0.1, None)
                        for f in self.fingers
                        for i in group
                    ),
                )
        if verbose:
            print(
                f"{direction * 90:+}°: wrist roll {np.degrees(roll[0]):.1f}° to {np.degrees(roll[-1]):.1f}°, minimum joint margin {math.degrees(margin):.1f}°, finger clearance to holder {clearance[0] * 1000:.2f} mm, lower layers {clearance[1] * 1000:.2f} mm"
            )

        return math.degrees(margin)

    def describe(self):
        z = 0.150
        offset, grip = self.fit(z)
        self.place(z, offset + 0.003, 0.80, self.center_yaw)
        print("Open finger gaps (mm):", (1000 * self.gaps()).round(2))
        q = self.place(z, offset, grip, self.center_yaw)
        print("Grasp angles (rad), pan through gripper:", q.round(5))
        print(
            f"Wrist offset {math.hypot(offset, 0.0009) * 1000:.2f} mm, gripper {100 * grip / 1.5:.1f}% open"
        )
        for f in self.fingers:
            points = np.zeros(6)
            nearest = min(
                self.top,
                key=lambda i: mj.mj_geomDistance(self.m, self.d, f, i, 0.1, None),
            )
            mj.mj_geomDistance(self.m, self.d, f, nearest, 0.1, points)
            print(
                self.m.mesh(self.m.geom_dataid[f]).name,
                "contact height (mm):",
                round(float(points[2] * 1000), 2),
            )


def sweep():
    feasible = []
    for mm in range(140, 301, 10):
        study = Study({"x": mm / 1000, "y": 0, "yaw_degrees": 0})
        try:
            margin = min(study.check(sign, verbose=False) for sign in (1, -1))
        except ValueError as error:
            print(f"{mm} mm: {error}")
            continue
        print(f"{mm} mm: {margin:.2f}° minimum joint margin")
        feasible.append((margin, mm))
    if not feasible:
        raise SystemExit("No feasible centreline samples")
    print("Largest minimum joint margin at", max(feasible)[1], "mm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true")
    if parser.parse_args().sweep:
        sweep()
    else:
        study = Study()
        try:
            study.describe()
            for direction in (1, -1):
                study.check(direction)
        except ValueError as error:
            raise SystemExit(f"Grasp path failed: {error}") from error
