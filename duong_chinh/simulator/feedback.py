"""Measurements and manual cube recovery from the free cube in the connected workbench."""

import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from layers import Layers
from reset_cube import CubeReset
from workbench import finger_meshes


class Feedback:
    def __init__(self, model: mj.MjModel, data: mj.MjData, directory: Path) -> None:
        self.path = directory / "cube-state.json"
        self.reset = CubeReset(directory)
        self.request = directory / "skill-request"
        self.skill_id = ""
        self.reference = None
        self.layers = Layers(model)
        self.origin = data.xpos[self.layers.core].copy()
        # Classify contacts by geometry so cubelet-to-cubelet contacts are ignored.
        bodies = model.geom_bodyid
        self.robot = np.array([model.body(i).name.startswith("arm_") for i in bodies])
        self.upper = np.zeros(model.ngeom, dtype=bool)
        self.fingers = finger_meshes(model)
        self.fixed = next(
            i for i, name in self.fingers.items() if name == "arm_fixed_finger"
        )
        self.cube_geoms = np.isin(bodies, self.layers.pieces)
        self.holder = bodies == model.body("fixture").id
        walls = self.holder & (model.geom_contype != 0)
        self.rim = np.max(data.geom_xpos[walls, 2] + model.geom_size[walls, 2])
        self.fixture_hit = False
        self.table = model.geom("tabletop").id
        self.table_contact_steps = 0
        self.unwanted = False
        self.touched = set()
        holder = data.body("fixture")
        self.fixture = [
            *holder.xpos[:2],
            float(np.degrees(np.arctan2(holder.xmat[3], holder.xmat[0]))),
        ]
        self.m = model
        self.d = data
        self.peak_yaw = self.peak_shift = 0.0
        self.last = -1.0

    def __call__(self) -> None:
        data = self.d
        layers = self.layers
        reset = self.reset.apply(self.m, data)
        layers.measure(data)
        if reset or self.request.exists():
            token = self.reset.result["id"] if reset else self.request.read_text()
            if not reset:
                self.request.unlink()
            if token != self.skill_id:
                self.skill_id = token
                self.origin = data.xpos[layers.core].copy()
                self.reference = layers.lower.copy()
                self.peak_yaw = self.peak_shift = 0.0
                self.fixture_hit = self.unwanted = False
                self.touched.clear()
                self.table_contact_steps = 0
                self.last = -1.0
        self.upper[:] = np.isin(self.m.geom_bodyid, layers.pieces[layers.top])
        pairs = data.contact.geom
        for ordered in (pairs, pairs[:, ::-1]):
            robot, other = ordered[self.robot[ordered[:, 0]]].T
            if (other == self.table).any():
                self.table_contact_steps += 1
            if self.holder[other].any():
                self.fixture_hit = True
            if self.fixture_hit or (self.cube_geoms[other] & ~self.upper[other]).any():
                self.unwanted = True
            for geom in robot[self.upper[other]]:
                mesh = self.m.geom_dataid[geom]
                if mesh >= 0 and self.m.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
                    self.touched.add(self.m.mesh(mesh).name)
        lower = layers.lower
        if self.reference is None:
            self.reference = lower.copy()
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
        # Project each cubelet's local bounding box onto world Z, including tilt.
        boxes = self.m.geom_aabb[self.cube_geoms]
        up = data.geom_xmat[self.cube_geoms, 6:9]
        bottoms = data.geom_xpos[self.cube_geoms, 2] + (
            up * boxes[:, :3] - abs(up) * boxes[:, 3:]
        ).sum(axis=1)
        # Relative rotation stays well defined even with the cube on its side.
        core = data.body("core")
        in_finger = data.geom_xmat[self.fixed].reshape(3, 3).T @ (
            core.xpos - data.geom_xpos[self.fixed]
        )
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "timestamp": time.time(),
                    "skill_id": self.skill_id,
                    "cube_reset": self.reset.result,
                    "on_table": bool(
                        (
                            (pairs == self.table).any(axis=1)
                            & self.cube_geoms[pairs].any(axis=1)
                        ).any()
                    ),
                    "table_contact_steps": self.table_contact_steps,
                    "piece_error_deg": layers.piece_error,
                    "center_in_finger_mm": (1000 * in_finger).tolist(),
                    "finger_friction": {
                        name: float(self.m.geom_friction[i, 0])
                        for i, name in self.fingers.items()
                    },
                    "rim_clearance_mm": float((bottoms.min() - self.rim) * 1000),
                    "fixture": self.fixture,
                    "simulation_seconds": data.time,
                    "camera_qpos": data.qpos.tolist(),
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
                    "turn": layers.turn,
                    "top_face": layers.face,
                    "top_pieces": layers.names[layers.top].tolist(),
                    "lower": self.peak_yaw,
                    "shift": self.peak_shift,
                    "warnings": int(data.warning.number.sum()),
                }
            )
        )
        tmp.replace(self.path)
