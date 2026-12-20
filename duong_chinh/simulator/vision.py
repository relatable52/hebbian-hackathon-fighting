"""Render synchronized RGB views of one connected workbench snapshot."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from arm_config import load_server_arms
from PIL import Image
from scene import build_scene
from settings import MujocoSettings
from workbench import TIMESTEP, environment


def scene(directory):
    with environment() as path:
        return build_scene(
            load_server_arms(directory),
            MujocoSettings(environment=path, timestep_seconds=TIMESTEP),
        )


def views(model, data):
    x, y, _ = data.body("fixture").xpos
    with mj.Renderer(model, height=480, width=640) as renderer:
        for name, az, el, distance in [
            ("top", 90, -90, 0.135),
            ("corner", 135, -27, 0.25),
            ("overview", 135, -35, 0.73),
        ]:
            cam = mj.MjvCamera()
            cam.lookat[:] = (
                [x, y, 0.059]
                if name == "top"
                else [x, y, 0.033]
                if name == "corner"
                else [0.155, 0.015, 0.1]
            )
            cam.azimuth = az
            cam.elevation = el
            cam.distance = distance
            renderer.update_scene(data, camera=cam)
            yield name, renderer.render()
        renderer.update_scene(data, camera="arm_wrist")
        yield "wrist", renderer.render()


# Median RGB values measured under the workbench lights. A fixed camera
# covers 112 mm vertically at sticker height (19 mm between centers).
COLORS = {
    "white": (255, 255, 255),
    "yellow": (255, 255, 74),
    "green": (39, 244, 119),
    "blue": (20, 113, 255),
    "orange": (255, 134, 58),
    "red": (215, 28, 31),
}


def read_top(rgb):
    """Return a row-major grid only if all nine stickers and seams are visible."""
    if rgb.shape != (480, 640, 3):
        raise ValueError("Expected the calibrated 640x480 overhead camera")
    # Check for dark plastic on both sides of every sticker. A partially
    # turned face or a clear view of bare wood should not count as a grid.
    rows = []
    palette = np.array(list(COLORS.values()), dtype=float)
    for y in (158, 240, 322):
        row = []
        for x in (238, 320, 402):
            for dx, dy in [(41, 0), (-41, 0), (0, 41), (0, -41)]:
                edge = rgb[y + dy - 10 : y + dy + 11, x + dx - 10 : x + dx + 11]
                if np.mean(edge.max(axis=2) < 55) < 0.12:
                    return None
            patch = rgb[y - 14 : y + 14, x - 14 : x + 14].astype(float)
            distances = np.linalg.norm(patch[:, :, None, :] - palette, axis=3)
            index = int(np.argmin(np.median(distances, axis=(0, 1))))
            if np.mean(distances[:, :, index] < 64) < 0.9:
                return None
            row.append(list(COLORS)[index])
        rows.append(row)
    return rows


def capture(directory, output):
    path = directory / "cube-state.json"
    if not path.exists():
        raise SystemExit("Start just server and just sim first.")
    model, data = scene(directory)
    state = json.loads(path.read_bytes())
    if "camera_qpos" not in state or not 0 <= time.time() - state["timestamp"] < 1:
        raise SystemExit("No fresh camera snapshot. Restart just sim or just sim-tape.")
    if len(state["camera_qpos"]) != model.nq:
        raise SystemExit("Simulator model changed. Restart the simulator.")
    data.qpos[:] = state["camera_qpos"]
    mj.mj_forward(model, data)
    folder = output / str(round(state["timestamp"] * 1e6))
    folder.mkdir(parents=True, exist_ok=False)
    result = {
        "timestamp": state["timestamp"],
        "simulation_seconds": state["simulation_seconds"],
        "images": {},
    }
    for name, rgb in views(model, data):
        filename = name + ".png"
        Image.fromarray(rgb).save(folder / filename)
        result["images"][name] = filename
        if name == "top":
            result["top_colors"] = read_top(rgb)
    result["status"] = "readable" if result["top_colors"] else "unclear"
    (folder / "observation.json").write_text(json.dumps(result, indent=2) + "\n")
    return folder, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder, result = capture(args.directory, args.output)
    if result["top_colors"]:
        for row in result["top_colors"]:
            print(" ".join(f"{color:>7}" for color in row))
    else:
        print("Unclear top face. Inspect the images before continuing.")
    print(folder.resolve() / "observation.json")
