"""Compose one MJCF scene for the interactive and RUA-driven workbenches."""

import math
import os
import tomllib
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco as mj
from cube import HERE, fixture, passive_cube

TIMESTEP = 0.001


@contextmanager
def environment(config=None):
    pose = (
        config
        if config is not None
        else tomllib.loads((HERE.parent / "config/workbench.toml").read_text())
    )
    x, y = pose["x"], pose["y"]
    angle = math.radians(pose["yaw_degrees"])
    # 70 mm square including the lip, on the 940 x 800 mm worktop.
    margin = 0.035 * (abs(math.sin(angle)) + abs(math.cos(angle)))
    if not (abs(x - 0.18) <= 0.47 - margin and abs(y) <= 0.4 - margin):
        raise ValueError("Fixture footprint extends beyond the worktop")
    quat = f"{math.cos(angle / 2)} 0 0 {math.sin(angle / 2)}"

    root = ET.parse(HERE / "environment.xml").getroot()
    cube = passive_cube()
    root.append(cube.find("compiler"))
    # Scope the cube's contact stiffness to puzzle parts, preserving the
    # original table and robot contact parameters.
    defaults = cube.find("default")
    defaults.set("class", "puzzle")
    ET.SubElement(root, "default").append(defaults)
    for asset in cube.find("asset"):
        if asset.get("type") != "skybox":
            root.find("asset").append(asset)

    world = root.find("worldbody")
    # The CAD seating surface is 2 mm above the underside of the base.
    holder = ET.SubElement(
        world,
        "body",
        name="fixture",
        childclass="puzzle",
        pos=f"{x} {y} .002",
        quat=quat,
    )
    fixture(root, holder)
    core = cube.find("worldbody/body")
    core.attrib.update(pos=f"{x} {y} .03055", quat=quat)
    ET.SubElement(core, "freejoint", name="base")
    world.append(core)

    # RUA's scene builder accepts a file path and resolves it synchronously.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "workbench.xml"
        ET.ElementTree(root).write(path, encoding="utf-8")
        yield path


def finger_meshes(model: mj.MjModel) -> dict[int, str]:
    return {
        i: model.mesh(mesh).name
        for i, mesh in enumerate(model.geom_dataid)
        if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
        and model.mesh(mesh).name in {"arm_fixed_finger", "arm_moving_finger"}
    }


def apply_tape(model: mj.MjModel) -> None:
    """Override sliding friction on both finger meshes only, when requested."""
    if "FINGER_FRICTION" in os.environ:
        friction = float(os.environ["FINGER_FRICTION"])
        if not math.isfinite(friction) or friction < 1:
            raise SystemExit("FINGER_FRICTION must be finite and at least 1")
        fingers = finger_meshes(model)
        if len(set(fingers.values())) != 2:
            raise RuntimeError("Expected both finger meshes")
        model.geom_friction[list(fingers), 0] = friction
