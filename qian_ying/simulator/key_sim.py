"""Preview the practice padlock workbench or connect it to a RUA SO-101 server."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
RUA = HERE.parents[2] / "rua"
FIXTURE = RUA / "examples/mujoco_sim"
ENVIRONMENT = HERE / "key_platform.xml"
TIMESTEP = 0.001

import mujoco
import numpy as np


def camera_snapshot(model, data):
    # A standalone snapshot needs neither RUA nor a server connection.
    snapshot = mujoco.MjData(model)
    snapshot.qpos[:] = data.qpos
    snapshot.qvel[:] = data.qvel
    snapshot.ctrl[:] = data.ctrl
    snapshot.time = data.time
    mujoco.mj_forward(model, snapshot)
    return snapshot


LOCK_LAYOUTS = {
    "supplied": {"fixture_xyz_m": [.165, .137, .105], "top_m": .204},
    # A separate lower surface keeps the original lock and its holder intact.
    "lowered": {"fixture_xyz_m": [.165, .190, -.075], "top_m": .024},
}


def standalone_scene(*, key_pose=None, lock_layout="supplied"):
    """Attach the same soft-gripper SO-101 for a local, unconnected preview."""
    sys.path.insert(0, str(FIXTURE))
    from scene import (scene_name, WRIST_CAMERA_NAME, WRIST_CAMERA_POSITION,
                       WRIST_CAMERA_QUATERNION, WRIST_CAMERA_FIELD_OF_VIEW_DEGREES)
    from so101_model import So101MujocoModelPin, prepare_so101_mujoco_model

    scene = mujoco.MjSpec.from_file(str(ENVIRONMENT))
    layout = LOCK_LAYOUTS[lock_layout]
    if lock_layout != "supplied":
        scene.body("lock_fixture").pos[:] = layout["fixture_xyz_m"]
        scene.geom("floor").pos[2] = -.180
        scene.worldbody.add_geom(name="robot_riser", type=mujoco.mjtGeom.mjGEOM_BOX,
                                 pos=[0., 0., -.090], size=[.055, .055, .090],
                                 rgba=[.22, .25, .28, 1.])
        scene.worldbody.add_geom(name="platform_support", type=mujoco.mjtGeom.mjGEOM_BOX,
                                 pos=[.275, 0., -.090], size=[.085, .070, .090],
                                 rgba=[.22, .28, .34, 1.])
    if key_pose is not None:
        key = scene.body("practice_key")
        key.pos[:] = key_pose[:3]
        key.quat[:] = key_pose[3:]
    pin = So101MujocoModelPin.load()
    model_path = prepare_so101_mujoco_model(pin)
    arm = mujoco.MjSpec.from_file(str(model_path))
    # Same nominal camera mount as the RUA-connected SO-101; the view moves
    # with the physical wrist camera board instead of the world.
    arm.body(pin.camera_board_frame).add_camera(
        name=WRIST_CAMERA_NAME, pos=WRIST_CAMERA_POSITION,
        quat=WRIST_CAMERA_QUATERNION, fovy=WRIST_CAMERA_FIELD_OF_VIEW_DEGREES,
    )
    scene.option = arm.option
    scene.worldbody.add_frame().attach_body(arm.worldbody.first_body(), "arm_", "")
    model = scene.compile()
    model.opt.timestep = TIMESTEP
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    data = mujoco.MjData(model)
    # An elevated free-space pose keeps the initial view clear of the platform.
    for name, angle in {"shoulder_pan": 1.25, "shoulder_lift": -0.65,
                        "elbow_flex": 0.48, "wrist_flex": 0.68,
                        "wrist_roll": 0.0, "gripper": 0.8}.items():
        data.joint(scene_name("arm", name)).qpos[0] = angle
        data.actuator(scene_name("arm", name)).ctrl[0] = angle
    mujoco.mj_forward(model, data)
    return model, data


def contact_geom_name(model, geom_id):
    geom = model.geom(geom_id)
    if geom.name:
        return geom.name
    # The pinned SO-101 model uses unnamed collision geoms for the fingers
    # and links. Resolve their mesh names so those contacts are observable.
    if geom.type[0] == mujoco.mjtGeom.mjGEOM_MESH:
        return model.mesh(geom.dataid[0]).name
    return model.body(geom.bodyid[0]).name


def key_contact_geoms(model, data):
    contacts = set()
    for contact in data.contact[:data.ncon]:
        names = (contact_geom_name(model, contact.geom1), contact_geom_name(model, contact.geom2))
        if any(name.startswith("key_collision_") for name in names):
            contacts.update(name for name in names if not name.startswith("key_collision_"))
    return contacts


def key_state(model, data):
    """Simulation ground truth for placement/contact checks on the evaluator side."""
    body = data.body("practice_key")
    velocity = data.joint("key_free").qvel
    lock = data.body("practice_padlock")
    platform_edge = data.site("platform_edge").xpos
    # The exposed part of the bow must be measured along the platform normal
    # even when the key is rotated in the plane.
    geom = model.geom("key_visual")
    mesh = model.mesh(geom.dataid[0])
    vertices = model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]]
    pose = data.geom(geom.id)
    world_vertices = vertices @ pose.xmat.reshape(3, 3).T + pose.xpos
    local_vertices = (world_vertices - body.xpos) @ body.xmat.reshape(3, 3)
    head_vertices = world_vertices[local_vertices[:, 0] <= -0.016]
    bow_min_x = np.min(head_vertices[:, 0])
    return {
        "sampled_monotonic_ns": time.monotonic_ns(),
        "sim_time_s": float(data.time),
        "position_m": body.xpos.tolist(),
        "quaternion_wxyz": body.xquat.tolist(),
        "linear_velocity_m_s": velocity[:3].tolist(),
        "angular_velocity_rad_s": velocity[3:].tolist(),
        "head_grasp_site_m": data.site("key_head_grasp").xpos.tolist(),
        "tip_site_m": data.site("key_tip").xpos.tolist(),
        "contact_geoms": sorted(key_contact_geoms(model, data)),
        "mass_kg": float(model.body_mass[model.body("practice_key").id]),
        "platform": {
            "pickup_edge_m": platform_edge.tolist(),
            "slide_goal_m": data.site("key_slide_goal").xpos.tolist(),
            "bow_overhang_m": float(platform_edge[0] - bow_min_x),
        },
        "lock": {
            "position_m": lock.xpos.tolist(),
            "quaternion_wxyz": lock.xquat.tolist(),
            "keyway_entry_m": data.site("lock_keyway_entry").xpos.tolist(),
            "keyway_rotation_matrix": data.site("lock_keyway_entry").xmat.reshape(3, 3).tolist(),
            "keyway_approach_m": data.site("lock_keyway_approach").xpos.tolist(),
            "keyway_depth_m": data.site("lock_keyway_depth").xpos.tolist(),
        },
    }


def lock_geometry_check(model, data):
    """Check the open keyway using the actual key's convex collision meshes."""
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.ctrl[:] = data.ctrl
    key_joint = probe.joint("key_free")
    entry = data.site("lock_keyway_entry")
    frame = entry.xmat.reshape(3, 3)
    # Key local +X points down into the opening, +Y spans the slot, and
    # local +Z (the thickness axis) is normal to the slot's long dimension.
    rotation = frame @ np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())

    def lock_contacts(depth, offset):
        # Centre the asymmetric blade in the slot. The tip extends 45 mm
        # from the key body origin; negative depth puts it above the opening.
        key_joint.qpos[:3] = entry.xpos + frame @ np.array(
            [offset - 0.00375, 0., 0.045 - depth]
        )
        key_joint.qpos[3:] = quat
        mujoco.mj_forward(model, probe)
        return sorted(name for name in key_contact_geoms(model, probe) if name.startswith("lock_"))

    # Confirm the blade can enter straight down from free space to 55 mm.
    for depth in np.linspace(-0.005, 0.055, 61):
        contacts = lock_contacts(depth, 0.)
        if contacts:
            raise RuntimeError(f"Aligned key intersects the lock at depth {depth:.3f} m: {contacts}")
    misaligned = lock_contacts(0.025, 0.008)
    bottomed = lock_contacts(0.058, 0.)
    if not misaligned or "lock_keyway_stop" not in bottomed:
        raise RuntimeError("Keyway does not block a misaligned or over-inserted key")
    return {
        "clear_insert_depth_m": 0.055,
        "misaligned_contact_geoms": misaligned,
        "depth_stop_contact_geoms": bottomed,
    }


def settle_check(model, data):
    """Confirm stable key placement and unobstructed initial lock placement."""
    initial = data.body("practice_key").xpos.copy()
    for _ in range(round(2 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    state = key_state(model, data)
    fixture_contacts = []
    for contact in data.contact[:data.ncon]:
        names = (contact_geom_name(model, contact.geom1), contact_geom_name(model, contact.geom2))
        if (any(name.startswith("lock_") or name == "platform_top" for name in names)
                and any(name.startswith("arm_") for name in names)):
            fixture_contacts.append(names)
    position = np.array(state["position_m"])
    if (abs(position[2] - 0.037) > 0.0008
            or np.linalg.norm(position[:2] - initial[:2]) > 0.002
            or np.linalg.norm(state["linear_velocity_m_s"]) > 0.002
            or np.linalg.norm(state["angular_velocity_rad_s"]) > 0.05
            or "platform_top" not in state["contact_geoms"]
            or state["platform"]["bow_overhang_m"] > -0.025
            or any(name.startswith("arm_") for name in state["contact_geoms"])
            or fixture_contacts
            or any(warning.number for warning in data.warning)):
        raise RuntimeError(f"Workbench placement failed to settle cleanly: {state}; fixture contacts: {fixture_contacts}")
    state["settled"] = True
    state["keyway_check"] = lock_geometry_check(model, data)
    return state


def slide_to_edge_check(model, data):
    """Test sliding on the platform using a horizontal force on the free key."""
    probe = mujoco.MjData(model)
    probe.qpos[:] = data.qpos
    probe.ctrl[:] = data.ctrl
    mujoco.mj_forward(model, probe)
    body_id = model.body("practice_key").id
    start = probe.body("practice_key").xpos.copy()
    goal = probe.site("key_slide_goal").xpos.copy()
    edge_x = probe.site("platform_edge").xpos[0]

    # Apply a controlled push at the key's centre of mass until it nears the
    # goal. Remove the force before the edge and let friction stop the key.
    # This tests the surface and key dynamics independently of robot motion.
    for _ in range(round(3 / model.opt.timestep)):
        if probe.body("practice_key").xpos[0] <= goal[0] + 0.0015:
            break
        velocity_x = probe.joint("key_free").qvel[0]
        probe.xfrc_applied[body_id, 0] = -np.clip(0.065 + 0.6 * (0.035 + velocity_x), 0, 0.12)
        mujoco.mj_step(model, probe)
        if key_contact_geoms(model, probe) - {"platform_top"}:
            raise RuntimeError("Key hit another object while sliding")
    else:
        raise RuntimeError("Key did not reach the pickup edge")

    probe.xfrc_applied[body_id] = 0
    for _ in range(round(0.8 / model.opt.timestep)):
        mujoco.mj_step(model, probe)
    mujoco.mj_forward(model, probe)
    state = key_state(model, probe)
    if (np.linalg.norm(np.array(state["position_m"]) - goal) > 0.002
            or not 0.016 <= state["platform"]["bow_overhang_m"] <= 0.020
            or state["head_grasp_site_m"][0] >= edge_x
            or probe.xipos[body_id, 0] <= edge_x
            or np.linalg.norm(state["linear_velocity_m_s"]) > 0.002
            or np.linalg.norm(state["angular_velocity_rad_s"]) > 0.05
            or state["contact_geoms"] != ["platform_top"]
            or any(warning.number for warning in probe.warning)):
        raise RuntimeError(f"Key did not settle at the pickup edge: {state}")
    return probe, {
        "slide_distance_m": float(start[0] - state["position_m"][0]),
        "position_m": state["position_m"],
        "bow_overhang_m": state["platform"]["bow_overhang_m"],
        "head_grasp_site_m": state["head_grasp_site_m"],
        "settled": True,
    }


def render_previews(model, data, directory, edge_data):
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.13, 0.025, 0.11]
    camera.distance = 0.66
    camera.azimuth, camera.elevation = 135, -30
    # Enable a high-resolution offscreen view for inspecting the key geometry.
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 1024)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 768)
    with mujoco.Renderer(model, 768, 1024) as renderer:
        for name, view in (("workbench", camera), ("key_overhead", "key_overhead"),
                           ("key_closeup", "key_closeup"), ("lock_front", "lock_front"),
                           ("lock_keyway", "lock_keyway")):
            renderer.update_scene(data, camera=view)
            Image.fromarray(renderer.render()).save(directory / f"{name}.png")
        for view in ("key_overhead", "key_closeup"):
            renderer.update_scene(edge_data, camera=view)
            Image.fromarray(renderer.render()).save(directory / f"{view}_at_edge.png")


def run_connected(directory):
    sys.path.insert(0, str(FIXTURE))
    from arm_config import load_server_arms
    from camera_server import CAMERA_SOCKET_NAME, CameraServer
    from PIL import Image
    from scene import (build_scene, camera_snapshot, command_delay_seconds,
                       overview_camera, scene_name)
    from settings import MujocoSettings
    from sim_plant import PlantArm, serve_plants

    configs = load_server_arms(directory)
    settings = MujocoSettings(environment=ENVIRONMENT, timestep_seconds=TIMESTEP)
    model, data = build_scene(configs, settings)
    renderer = None
    views = {"overview": overview_camera(configs), "key_overhead": "key_overhead",
             "key_closeup": "key_closeup", "lock_front": "lock_front",
             "lock_keyway": "lock_keyway"}
    for arm in configs:
        views["wrist" if len(configs) == 1 else f"{arm}_wrist"] = scene_name(arm, "wrist")

    def render(camera):
        nonlocal renderer
        if renderer is None:
            renderer = mujoco.Renderer(model, 480, 640)
        renderer.update_scene(camera_snapshot(model, data), camera=views[camera])
        buffer = io.BytesIO()
        Image.fromarray(renderer.render()).save(buffer, format="JPEG", quality=90)
        return buffer.getvalue()

    cameras = CameraServer(directory / CAMERA_SOCKET_NAME, sorted(views), render)
    arms = {}
    for name, config in configs.items():
        if config.sim_plant is None:
            raise ValueError(f"{name} has no simulator plant configuration")
        joints = [scene_name(name, joint) for joint in config.server.joint_names]
        gripper = (scene_name(name, settings.gripper_joint)
                   if config.simulation_model.gripper_force_fraction is not None else None)
        arms[name] = PlantArm(
            joint_names=joints, controller_joint_names=config.driven_joints,
            actuator_names=joints, gripper_joint=gripper, gripper_actuator=gripper,
            effort_per_newton_metre=config.simulation_model.effort_per_newton_metre(settings.rated_actuator_force),
            reported_load_percent_per_radian_of_lead=config.reported_load_percent_per_radian_of_lead,
            command_delay_seconds=command_delay_seconds(model, name),
            step_timeout_seconds=config.sim_plant.reply_timeout_seconds,
        )
    state_path = directory / "key-state.json"
    next_state = 0.0

    def after_step():
        nonlocal next_state
        if data.time >= next_state:
            temporary = state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(key_state(model, camera_snapshot(model, data))) + "\n")
            temporary.replace(state_path)
            next_state = data.time + 0.05
        cameras.serve_pending()

    print(f"Practice-key simulator connected to {directory}; ground truth: {state_path}", flush=True)
    try:
        serve_plants(model, data, arms, directory, after_step=after_step)
    finally:
        cameras.close()
        if renderer is not None:
            renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--socket-directory", type=Path, help="Run as a plant for a local RUA simulator server")
    mode.add_argument("--viewer", action="store_true", help="Open a standalone interactive MuJoCo scene")
    mode.add_argument("--check", action="store_true", help="Run a headless placement and stability check")
    parser.add_argument("--render", type=Path, help="Save the checked scene's preview images to this directory")
    args = parser.parse_args()
    if args.render and not args.check:
        parser.error("--render is available with --check")
    if args.socket_directory:
        run_connected(args.socket_directory)
        return
    model, data = standalone_scene()
    if args.viewer:
        import mujoco.viewer
        mujoco.viewer.launch(model, data, show_left_ui=False)
    else:
        result = settle_check(model, data)
        edge_data, result["slide_check"] = slide_to_edge_check(model, data)
        if args.render:
            render_previews(model, data, args.render, edge_data)
            (args.render / "placement.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
