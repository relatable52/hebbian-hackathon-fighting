"""Loop the offline edge placement plan in the MuJoCo viewer."""

import argparse
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
from table_reach import table_plan

FPS = 50


def replay():
    search, mid, q, xyz, r, path = table_plan()
    s = search.s
    frames = []
    for start, end, seconds in [(search.start, mid, 1.6), (mid, q, 2.2)]:
        for w in np.linspace(start, end, round(FPS * seconds)):
            if not search.clear(w):
                raise RuntimeError("Preview path obstructed")
            frames.append(s.d.qpos.copy())

    def capture(data):
        if (
            round(data.time / s.m.opt.timestep) % round(1 / (FPS * s.m.opt.timestep))
            == 0
        ):
            frames.append(data.qpos.copy())

    result = search.settle(q, xyz, r, path, capture)
    if result is None:
        raise RuntimeError("Cube did not settle with +X up")
    print(f"Preview settled at {np.round(result[0] * 1000, 2)} mm", flush=True)
    frames.extend([s.d.qpos.copy()] * FPS)
    return s.m, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    model, frames = replay()
    if args.headless:
        return
    data = mj.MjData(model)
    with mj.viewer.launch_passive(model, data, show_left_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0.18, 0.095, 0.135]
            viewer.cam.azimuth = 145
            viewer.cam.elevation = -28
            viewer.cam.distance = 0.57
        start = time.monotonic()
        while viewer.is_running():
            index = int((time.monotonic() - start) * FPS) % len(frames)
            with viewer.lock():
                data.qpos[:] = frames[index]
                mj.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.01)


if __name__ == "__main__":
    main()
