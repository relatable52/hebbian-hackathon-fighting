"""Read-only measurements from the free cube in the connected workbench."""

import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from cube import yaw


class Feedback:
    def __init__(self, model: mj.MjModel, data: mj.MjData, directory: Path) -> None:
        self.path = directory / "cube-state.json"
        core = model.body("core").id
        pieces = np.flatnonzero(model.body_parentid == core)
        self.top = [i for i in pieces if "pZ" in model.body(i).name]
        self.lower = [i for i in pieces if i not in self.top]
        self.origin = data.xpos[core].copy()
        self.reference = yaw(data, self.lower)
        # Classify contacts by geometry so cubelet-to-cubelet contacts are ignored.
        bodies = model.geom_bodyid
        self.robot = np.array([model.body(i).name.startswith("arm_") for i in bodies])
        self.obstacles = np.isin(bodies, [*self.lower, model.body("fixture").id])
        self.upper = np.isin(bodies, self.top)
        self.fingers = {
            i: model.mesh(mesh).name
            for i, mesh in enumerate(model.geom_dataid)
            if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
            and model.mesh(mesh).name in {"arm_fixed_finger", "arm_moving_finger"}
        }
        self.cube_geoms = self.upper | np.isin(bodies, self.lower)
        self.holder = bodies == model.body("fixture").id
        self.fixture_hit = False
        self.unwanted = False
        self.touched = set()
        self.fixture = [*self.origin[:2], float(self.reference[0])]
        self.m = model
        self.d = data
        self.peak_yaw = self.peak_shift = 0.0
        self.last = -1.0

    def __call__(self) -> None:
        data = self.d
        pairs = data.contact.geom
        for ordered in (pairs, pairs[:, ::-1]):
            robot, other = ordered[self.robot[ordered[:, 0]]].T
            if self.holder[other].any():
                self.fixture_hit = True
            if self.obstacles[other].any():
                self.unwanted = True
            for geom in robot[self.upper[other]]:
                mesh = self.m.geom_dataid[geom]
                if mesh >= 0 and self.m.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
                    self.touched.add(self.m.mesh(mesh).name)
        lower = yaw(data, self.lower)
        self.peak_yaw = max(
            self.peak_yaw,
            float(np.max(abs((lower - self.reference + 180) % 360 - 180))),
        )
        self.peak_shift = max(
            self.peak_shift,
            float(np.linalg.norm(data.body("core").xpos - self.origin) * 1000),
        )
        if data.time - self.last < 0.09:
            return
        self.last = data.time
        turn = (yaw(data, self.top) - np.median(lower) + 180) % 360 - 180
        # Report current load-bearing contacts separately from historical touches.
        contacts = []
        force = np.zeros(6)
        for index in np.flatnonzero(self.robot[pairs].any(axis=1)):
            a, b = pairs[index]
            if b in self.fingers:
                a, b = b, a
            if a not in self.fingers or not self.cube_geoms[b]:
                continue
            mj.mj_contactForce(self.m, data, index, force)
            if force[0] > 0:
                contacts.append(
                    {
                        "finger": self.fingers[a],
                        "piece": self.m.body(self.m.geom_bodyid[b]).name,
                        "normal_newtons": float(force[0]),
                    }
                )
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "timestamp": time.time(),
                    "fixture": self.fixture,
                    "simulation_seconds": data.time,
                    "position_m": data.body("core").xpos.tolist(),
                    "quaternion_wxyz": data.body("core").xquat.tolist(),
                    "lower_yaw_deg": float(np.median(lower)),
                    "contacts": contacts,
                    "touched": sorted(self.touched),
                    "unwanted": self.unwanted,
                    "fixture_hit": self.fixture_hit,
                    "supported": bool(
                        (
                            self.holder[pairs].any(axis=1)
                            & self.cube_geoms[pairs].any(axis=1)
                        ).any()
                    ),
                    "turn": [float(turn.min()), float(turn.max())],
                    "lower": self.peak_yaw,
                    "shift": self.peak_shift,
                    "warnings": int(data.warning.number.sum()),
                }
            )
        )
        tmp.replace(self.path)
