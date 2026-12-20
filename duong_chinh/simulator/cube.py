"""Standalone contact test for the puzzle cube and the corner fixture."""

import argparse
import copy
import math
import os
import threading
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "assets/mujoco_cube"
STL = HERE / "assets/fixture/fixture.stl"


def fixture(root, world):
    asset = root.find("asset")
    ET.SubElement(asset, "mesh", name="holder", file=str(STL), scale=".001 .001 .001")
    ET.SubElement(
        world,
        "geom",
        type="mesh",
        mesh="holder",
        contype="0",
        conaffinity="0",
        rgba=".12 .48 .56 1",
    )

    def box(pos, size):
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, size)),
            rgba="0 0 0 0",
            group="3",
        )

    box([0, 0, -0.001], [0.031, 0.031, 0.001])
    for x in (-1, 1):
        box([x * 0.030, 0, 0.0025], [0.001, 0.015, 0.0025])
        box([0, x * 0.030, 0.0025], [0.015, 0.001, 0.0025])
        for y in (-1, 1):
            if os.getenv("ROUNDED_FIXTURE") == "1":
                # STL section at y=21 mm: 29 mm inner wall, R2 at z=20 mm,
                # followed by a flared lip reaching x=33 mm at z=24 mm.
                for order in ((0, 1, 2), (1, 0, 2)):

                    def oriented(values, order=order):
                        return [values[i] for i in order]

                    box(
                        oriented([x * 0.032, y * 0.022, 0.010]),
                        oriented([0.003, 0.007, 0.010]),
                    )
                    box(
                        oriented([x * 0.034, y * 0.0225, 0.0225]),
                        oriented([0.001, 0.0045, 0.0025]),
                    )
                    ends = [
                        v
                        for t in (0.017, 0.027)
                        for v in oriented([x * 0.031, y * t, 0.020])
                    ]
                    ET.SubElement(
                        world,
                        "geom",
                        type="capsule",
                        size=".002",
                        fromto=" ".join(map(str, ends)),
                        rgba="0 0 0 0",
                        group="3",
                    )
                continue
            box([x * 0.030, y * 0.022, 0.012], [0.001, 0.007, 0.012])
            box([x * 0.022, y * 0.030, 0.012], [0.007, 0.001, 0.012])


def build(seated):
    root = passive_cube()
    world = root.find("worldbody")
    core = world.find("body")
    core.set("pos", "0 0 .02855")
    if seated:
        ET.SubElement(core, "freejoint", name="base")
        fixture(root, world)
        add_floor(world)
    return add_pads(root, world)


def add_floor(world):
    ET.SubElement(
        world,
        "geom",
        type="plane",
        size=".2 .2 .01",
        pos="0 0 -.002",
        rgba=".22 .26 .31 1",
    )


def passive_cube():
    root = ET.parse(SOURCE / "cube_3x3x3.xml").getroot()
    root.remove(root.find("actuator"))
    root.find("compiler").set("texturedir", str(SOURCE / "assets"))
    root.find("option").set("timestep", ".001")
    root.find("size").set("memory", "8M")
    root.find("statistic").attrib.update(center="0 0 .0285", extent=".12")
    ET.SubElement(root.find("default"), "geom", solref=".005 1")
    root.find("visual/global").attrib.update(azimuth="135", elevation="-25")
    return root


def add_pads(root, world):
    # Two prescribed pads touch the cube through contact only.
    for side in (-1, 1):
        pad = ET.SubElement(
            world, "body", name=f"pad{side}", mocap="true", pos=f"{side * 0.04} 0 .0475"
        )
        ET.SubElement(
            pad,
            "geom",
            type="box",
            size=".003 .025 .006",
            friction="1 .005 .0001",
            rgba=".44 .8 .96 .8",
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def ramp(t):
    return 0.5 - 0.5 * math.cos(math.pi * min(1, max(0, t)))


def drive(data, t, direction):
    """Close to a 57.4 mm gap, sweep a quarter turn, then withdraw."""
    angle = direction * math.pi / 2 * ramp((t - 0.6) / 2)
    radius = 0.04 - 0.0083 * (ramp((t - 0.25) / 0.3) - ramp((t - 2.7) / 0.3))
    for i, side in enumerate((-1, 1)):
        data.mocap_pos[i] = [
            side * radius * math.cos(angle),
            side * radius * math.sin(angle),
            0.0475,
        ]
        data.mocap_quat[i] = [math.cos(angle / 2), 0, 0, math.sin(angle / 2)]


def yaw(data, ids):
    mat = data.xmat[ids]
    return np.degrees(np.arctan2(mat[:, 3], mat[:, 0]))


def trial(model, direction, viewer=None, display=None):
    """Replay from solved, including a second of settling after pad release."""
    data = mj.MjData(model)
    core = model.body("core").id
    pieces = [i for i in range(model.nbody) if model.body_parentid[i] == core]
    top = [i for i in pieces if "pZ" in model.body(i).name]
    lower = [i for i in pieces if i not in top]
    assert len(top) == 9 and len(lower) == 17 and model.nu == 0
    start = time.monotonic()
    peak_shift = peak_yaw = 0.0
    ticks = round(4 / model.opt.timestep)
    for step in range(ticks):
        drive(data, step * model.opt.timestep, direction)
        mj.mj_step(model, data)
        peak_shift = max(
            peak_shift, np.linalg.norm(data.xpos[core] - [0, 0, 0.02855]) * 1000
        )
        peak_yaw = max(peak_yaw, abs(yaw(data, lower)).max())
        if viewer is not None and (step % 16 == 0 or step == ticks - 1):
            if not viewer.is_running():
                return False
            display.qpos[:] = data.qpos
            display.qvel[:] = data.qvel
            display.mocap_pos[:] = data.mocap_pos
            display.mocap_quat[:] = data.mocap_quat
            display.time = data.time
            viewer.sync(state_only=True)
            time.sleep(max(0, start + data.time - time.monotonic()))
    turn = yaw(data, top) - np.median(yaw(data, lower))
    seated = model.body("core").jntnum[0] > 0
    passed = (
        np.max(abs(turn - direction * 90)) < 5
        and peak_yaw < 3
        and peak_shift < 2
        and not data.warning.number.any()
        and abs(data.time - 4) < 1e-6
    )
    print(
        f"{'PASS' if passed else 'FAIL'} {'Fixture' if seated else 'Fixed core'} {direction * 90:+}°: "
        f"top {turn.min():.2f}..{turn.max():.2f}°, peak lower yaw {peak_yaw:.2f}°, "
        f"peak core displacement {peak_shift:.2f} mm, {data.time / (time.monotonic() - start):.1f}x real time, warnings {data.warning.number.sum()}",
        flush=True,
    )
    return passed


def interactive(seated):
    import mujoco.viewer

    model = build(seated)
    visual = copy.copy(model)
    display = mj.MjData(visual)
    requested = 1

    def on_key(key):
        nonlocal requested
        if key in (ord("T"), ord("Y")):
            requested = 1 if key == ord("T") else -1

    print("T: replay +90°   Y: replay -90°   Close the window to quit.", flush=True)
    existing_threads = set(threading.enumerate())
    with mujoco.viewer.launch_passive(
        visual, display, key_callback=on_key, show_left_ui=False, show_right_ui=False
    ) as viewer:
        while viewer.is_running():
            if requested:
                direction, requested = requested, 0
                trial(model, direction, viewer, display)
            else:
                viewer.sync(state_only=True)
                time.sleep(1 / 60)
    # Let GLFW finish destroying its window before Python unloads the GL backend.
    for thread in set(threading.enumerate()) - existing_threads:
        thread.join(timeout=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cube", "fixture", "check"])
    args = parser.parse_args()
    if args.mode == "check":
        results = [
            trial(build(seated), direction)
            for seated in (False, True)
            for direction in (-1, 1)
        ]
        raise SystemExit(0 if all(results) else 1)
    interactive(args.mode == "fixture")
