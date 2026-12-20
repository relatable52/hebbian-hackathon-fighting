"""Passive drop tests using the workbench collision model and no finger contact."""

import itertools

import mujoco as mj
import numpy as np
from cube import yaw
from run import build_scene


def main():
    model, initial = build_scene()
    core = model.body("core").id
    pieces = np.flatnonzero(model.body_parentid == core)
    origin = initial.body("core").xpos.copy()
    origin[2] = 0.0305
    walls = (model.geom_bodyid == model.body("fixture").id) & (model.geom_contype != 0)
    rim = max(initial.geom_xpos[walls, 2] + model.geom_size[walls, 2])
    boxes = np.isin(model.geom_bodyid, pieces)
    bounds = model.geom_aabb[boxes]
    data = mj.MjData(model)

    def trial(height, axis, angle, dx):
        mj.mj_resetData(model, data)
        data.qpos[:] = initial.qpos
        data.ctrl[:] = initial.ctrl
        base = data.joint("base").qpos
        base[:3] = origin + [dx / 1000, 0, 0]
        mj.mju_axisAngle2Quat(base[3:], np.eye(3)[axis], np.deg2rad(angle))
        mj.mj_forward(model, data)
        up = data.geom_xmat[boxes, 6:9]
        bottom = min(
            data.geom_xpos[boxes, 2]
            + (up * bounds[:, :3] - abs(up) * bounds[:, 3:]).sum(axis=1)
        )
        base[2] += rim + height / 1000 - bottom
        mj.mj_step(model, data, nstep=round(1 / model.opt.timestep))
        mj.mj_forward(model, data)
        angles = yaw(data, pieces)
        error = np.linalg.norm(base[:3] - origin) * 1000
        tilt = np.rad2deg(np.arccos(np.clip(data.body("core").xmat[8], -1, 1)))
        return (
            error < 2
            and tilt < 2
            and max(abs(angles)) < 3
            and np.ptp(angles) < 2
            and not data.warning.number.any()
            and np.linalg.norm(data.joint("base").qvel) < 0.05
        )

    print("mm above rim | axis | initial angle | x offsets -1, 0, +1 mm (P/F)")
    for h, axis in itertools.product((3, 8, 15), (2, 1)):
        for angle in (0, 1, 2, 3, 5, 8):
            outcomes = "".join(
                "P" if trial(h, axis, angle, x) else "F" for x in (-1, 0, 1)
            )
            print(h, ("pitch", "yaw")[axis - 1], angle, outcomes, flush=True)


if __name__ == "__main__":
    main()
