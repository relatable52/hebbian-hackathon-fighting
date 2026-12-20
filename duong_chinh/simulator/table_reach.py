"""Offline table handoff search. No powered motion or live plant changes."""

import itertools
import math

import mujoco as mj
import numpy as np
from reach import Study, rotate

HALF = 0.0285
HEIGHT = 0.138
HOVER = 0.037


def pitch(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def yaw(a):
    r = np.eye(3)
    r[:2, :2] = rotate(a)
    return r


def planar(s, radius, height, angle):
    """Both elbow branches for the wrist flex pivot at a given pitch."""
    u, v = np.array([radius, height]) - s.shoulder
    a, b = s.lengths
    cos = (u * u + v * v - a * a - b * b) / (2 * a * b)
    if abs(cos) > 1:
        return
    for bend in (math.acos(cos), -math.acos(cos)):
        lift = (
            s.neutral[0]
            - math.atan2(v, u)
            - math.atan2(b * math.sin(bend), a + b * math.cos(bend))
        )
        elbow = bend + s.neutral[1] - s.neutral[0]
        joints = (np.array([lift, elbow, angle - lift - elbow]) + np.pi) % (
            2 * np.pi
        ) - np.pi
        if np.all(joints >= s.limits[1:4, 0]) and np.all(joints <= s.limits[1:4, 1]):
            yield joints


class Search:
    def __init__(self):
        self.s = s = Study()
        self.offset, self.grip = s.fit(HEIGHT, whole=True)
        self.cube = set(s.top + s.lower)
        table = s.m.geom("tabletop").id
        self.table = table
        self.top = s.d.geom_xpos[table, 2] + s.m.geom_size[table, 2]
        self.roll = s.ids[4]
        # MuJoCo updates these views after every forward kinematics call.
        self.frame = s.d.xmat[s.m.jnt_bodyid[self.roll]].reshape(3, 3)
        self.base = s.d.joint("base").qpos

    def attach(self, jaw):
        s = self.s
        self.start = s.place(HEIGHT + 0.04, self.offset, self.grip, jaw)
        self.initial = self.frame.copy()
        self.local = self.initial.T @ (np.r_[s.center, 0.0705] - s.d.xanchor[self.roll])
        self.roll_angle = s.bias + jaw

    def held(self):
        center = self.s.d.xanchor[self.roll] + self.frame @ self.local
        return center, self.frame @ self.initial.T

    def clear(self, q, pose=None, allow=False):
        s = self.s
        if np.any(q < s.limits[:, 0]) or np.any(q > s.limits[:, 1]):
            return False
        s.set_arm(q)
        center, rot = self.held() if pose is None else pose
        self.base[:3] = center
        mj.mju_mat2Quat(self.base[3:], rot.ravel())
        mj.mj_fwdPosition(s.m, s.d)
        for a, b in s.d.contact.geom:
            if a in self.cube and b in self.cube:
                continue
            if b in self.cube:
                a, b = b, a
            if a in self.cube and (
                b == self.table or ((allow or pose is None) and b in s.fingers)
            ):
                continue
            if a in self.cube or a in s.robot or b in s.robot:
                return False
        return True

    def placement(self, angle, bearing, radius):
        s = self.s
        # Solve in the arm's radial plane. The wrist roll is adjusted so one
        # cube edge is parallel to the wrist flex axis.
        s.set_arm(np.array([0, 0, 0, angle, self.roll_angle, self.grip]))
        center, rot = self.held()
        dr, _, dz = center - s.d.xanchor[s.ids[3]]
        height = self.top + HALF * abs(rot[2]).sum()
        for joints in planar(s, radius - dr, height - dz, angle):
            q = np.r_[-bearing, joints, self.roll_angle, self.grip]
            s.set_arm(q)
            xyz, r = self.held()
            assert abs(xyz[2] - height) < 1e-5
            yield q, xyz, r

    def vertical(self, pose, bearing):
        s = self.s
        center, _ = pose
        for a in (bearing, bearing + np.pi / 2, bearing - np.pi / 2, bearing + np.pi):
            path = []
            for h, extra, g in [
                (HOVER, 0.003, 0.9),
                (0, 0.003, 0.9),
                (0, 0, self.grip),
            ]:
                xy = center[:2] + rotate(a) @ [-self.offset - extra, -0.0009]
                try:
                    q = s.ik(xy, center[2] + HEIGHT - 0.0305 + h, a, g)
                except ValueError:
                    break
                if not self.clear(q, pose, allow=not extra):
                    break
                path.append(q)
            if len(path) != 3 or max(abs(s.gaps(whole=True))) > 0.00005:
                continue
            if all(
                self.clear(q, pose) and min(s.gaps(whole=True)) > 0.001
                for q in np.linspace(*path[:2], 21)
            ) and all(self.clear(q, pose) for q in np.linspace(*path[1:], 12)[:-1]):
                return path
        return None

    def release(self, q, center, rot, angle, bearing):
        s = self.s
        # Withdraw parallel to the tool with the jaw open.
        opened = q.copy()
        opened[-1] = 0.95
        if not all(
            self.clear(w, (center, rot), True) for w in np.linspace(q, opened, 10)
        ):
            return
        pivot = s.d.xanchor[s.ids[3]].copy()
        radius = (pivot[:2] - s.base) @ rotate(bearing)[:, 0]
        path = [opened]
        for dist in np.linspace(0.002, 0.064, 32):
            candidates = list(
                planar(
                    s,
                    radius
                    - dist * np.cos(angle)
                    - min(0.001, dist * 0.15) * np.sin(angle),
                    pivot[2]
                    + dist * np.sin(angle)
                    - min(0.001, dist * 0.15) * np.cos(angle),
                    angle,
                )
            )
            if not candidates:
                return
            joints = min(candidates, key=lambda v: np.linalg.norm(v - path[-1][1:4]))
            w = np.r_[-bearing, joints, opened[4:]]
            if not self.clear(w, (center, rot)) or np.max(abs(w - path[-1])) > 0.15:
                return
            path.append(w)
        return path

    def carry(self, q, angle):
        """Flex above the fixture before swinging out to the side."""
        mid = self.start.copy()
        mid[3] -= np.pi / 2 - angle
        for w in np.vstack(
            [np.linspace(self.start, mid, 61), np.linspace(mid, q, 101)]
        ):
            if not self.clear(w):
                return False
            xyz, r = self.held()
            if xyz[2] - HALF * abs(r[2]).sum() < self.top - 1e-5:
                return False
        return True

    def settle(self, q, xyz, r, path, capture=None):
        """Prescribe only the arm during withdrawal. Let gravity move the puzzle."""
        s = self.s
        m, d = s.m, s.d
        if not self.clear(q, (xyz, r), True):
            return None
        dofs = m.jnt_dofadr[s.ids]
        prev = q
        segments = [(q, path[0], 0.15)]
        segments.extend((a, b, 0.10) for a, b in itertools.pairwise(path))
        segments.append((path[-1], path[-1], 0.7))
        for start, end, duration in segments:
            n = round(duration / m.opt.timestep)
            for w in np.linspace(start, end, n + 1)[1:]:
                d.qpos[s.q] = w
                d.qvel[dofs] = (w - prev) / m.opt.timestep
                d.ctrl[:] = w
                prev = w
                mj.mj_step(m, d)
                if capture is not None:
                    capture(d)
                for a, b in d.contact.geom:
                    if b in s.robot:
                        a, b = b, a
                    if a in s.robot and not (a in s.fingers and b in self.cube):
                        return None
        mj.mj_forward(m, d)
        center = d.body("core").xpos.copy()
        rotation = d.body("core").xmat.reshape(3, 3).copy()
        # Compare each piece orientation to the core after the edge rolls over.
        traces = d.xmat[s.m.body_parentid == m.body("core").id] @ rotation.ravel()
        if (
            min(traces) < 1 + 2 * np.cos(np.deg2rad(2))
            or rotation[2, 0] < np.cos(np.deg2rad(2))
            or abs(center[2] - self.top - HALF) > 0.001
            or d.warning.number.any()
            or np.linalg.norm(d.joint("base").qvel) > 0.05
        ):
            return None
        return center, rotation

    def trial(self, jaw, angle, bearing, radius):
        mj.mj_resetData(self.s.m, self.s.d)
        self.attach(jaw)
        for q, xyz, rot in self.placement(angle, bearing, radius):
            if not self.carry(q, angle):
                continue
            path = self.release(q, xyz, rot, angle, bearing)
            if path is None:
                continue
            pose = self.settle(q, xyz, rot, path)
            if pose is None:
                return None
            center, r = pose
            # Local -Z points outward after the quarter turn.
            heading = math.atan2(-r[1, 2], -r[0, 2])
            vertical = self.vertical(pose, heading)
            if vertical is None or not all(
                self.clear(w, pose) for w in np.linspace(path[-1], vertical[0], 101)
            ):
                return None
            return xyz, center, heading
        return None


def table_plan(radius=0.255, bearing_deg=45):
    search = Search()
    search.attach(0)
    angle = math.radians(35)
    bearing = math.radians(bearing_deg)
    for q, xyz, r in search.placement(angle, bearing, radius):
        if search.carry(q, angle):
            path = search.release(q, xyz, r, angle, bearing)
            if path:
                mid = search.start.copy()
                mid[3] -= math.radians(55)
                return search, mid, q, xyz, r, path
    raise RuntimeError("No clear table route")


def main():
    search = Search()
    s = search.s
    if not np.allclose(s.center, [0.22, 0]) or abs(s.center_yaw) > 1e-6:
        raise SystemExit("Use the default fixture for this study.")
    bearing = np.deg2rad(45)
    grasps = {"X": 0, "Y": np.pi / 2, "Y-": -np.pi / 2}
    print("Flat placement at 45° bearing, 2 mm radial grid from 180 to 450 mm")
    for name, jaw in grasps.items():
        search.attach(jaw)
        reached = []
        clear = 0
        for radius in np.arange(0.18, 0.451, 0.002):
            for q, xyz, r in search.placement(0, bearing, radius):
                reached.append(radius)
                clear += int(search.clear(q))
        print(
            f"{name}: {min(reached) * 1000:.0f}–{max(reached) * 1000:.0f} mm reachable, {clear} collision-free"
        )
    print("Edge placement with prescribed 20 mm/s withdrawal and passive settling")
    print(
        "grasp tilt radius(mm) | table contact center -> settled center (mm) | heading"
    )
    successes = 0
    for name, jaw in grasps.items():
        for deg in (30, 35, 40):
            for radius in (0.245, 0.255, 0.265):
                result = search.trial(jaw, math.radians(deg), bearing, radius)
                if result is not None:
                    start, end, heading = result
                    print(
                        f"{name:2} {deg}° {radius * 1000:.0f} | {np.round(1000 * start, 1)} -> {np.round(1000 * end, 1)} | {math.degrees(heading):.2f}°"
                    )
                    successes += 1
    print(f"{successes} of 27 candidates passed. This sweep excludes powered motion.")


if __name__ == "__main__":
    main()
