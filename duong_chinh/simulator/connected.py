"""RUA owns stepping. The desktop viewer receives snapshots of the workbench."""

import contextlib
import copy
import math
import time
from argparse import ArgumentParser
from pathlib import Path

import mujoco
import mujoco.viewer
from arm_config import load_server_arms
from feedback import Feedback
from scene import build_scene, command_delay_seconds, scene_name
from settings import MujocoSettings
from sim_plant import PlantArm, serve_plants
from workbench import TIMESTEP, apply_tape, environment


class ViewerClosed(Exception):
    pass


def run(directory: Path, headless: bool, top_angle: float = 0) -> None:
    configs = load_server_arms(directory)
    with environment() as path:
        settings = MujocoSettings(environment=path, timestep_seconds=TIMESTEP)
        model, data = build_scene(configs, settings)
    apply_tape(model)
    # Seed a partially turned face once, before connecting. The live cube
    # remains passive and only physical forces can move it thereafter.
    if not -90 <= top_angle <= 90:
        raise SystemExit("Initial top angle must be between -90 and 90 degrees")
    if top_angle:
        angle = math.radians(top_angle)
        for i in range(model.nbody):
            name = model.body(i).name
            if model.body_parentid[i] == model.body("core").id and "pZ" in name.split(
                "_"
            ):
                data.joint(name).qpos[:] = (
                    [angle]
                    if name == "pZ"
                    else [math.cos(angle / 2), 0, 0, math.sin(angle / 2)]
                )
        mujoco.mj_forward(model, data)
    arms = {}
    for name, config in configs.items():
        if config.sim_plant is None:
            raise ValueError(f"{name} has no simulator transport configured")
        simulation = config.simulation_model
        gripper = (
            scene_name(name, settings.gripper_joint)
            if simulation.gripper_force_fraction is not None
            else None
        )
        joints = [scene_name(name, joint) for joint in config.server.joint_names]
        arms[name] = PlantArm(
            joint_names=joints,
            actuator_names=joints,
            controller_joint_names=config.driven_joints,
            gripper_joint=gripper,
            gripper_actuator=gripper,
            command_delay_seconds=command_delay_seconds(model, name),
            effort_per_newton_metre=simulation.effort_per_newton_metre(
                settings.rated_actuator_force
            ),
            reported_load_percent_per_radian_of_lead=config.reported_load_percent_per_radian_of_lead,
            step_timeout_seconds=config.sim_plant.reply_timeout_seconds,
        )

    print(f"Connecting to RUA in {directory} for {', '.join(arms)}", flush=True)
    feedback = Feedback(model, data, directory)
    if headless:
        serve_plants(model, data, arms, directory, after_step=feedback)
        return

    # Never feed viewer controls, mouse forces or solver edits back into the plant.
    display = copy.copy(model)
    snapshot = mujoco.MjData(display)
    with mujoco.viewer.launch_passive(
        display, snapshot, show_left_ui=False, show_right_ui=False
    ) as viewer:
        next_frame = 0.0

        def refresh() -> None:
            feedback()
            nonlocal next_frame
            if not viewer.is_running():
                raise ViewerClosed
            now = time.monotonic()
            if now < next_frame:
                return
            next_frame = now + 1 / 60
            snapshot.time = data.time
            snapshot.qpos[:] = data.qpos
            snapshot.qvel[:] = data.qvel
            snapshot.ctrl[:] = data.ctrl
            viewer.sync(state_only=True)

        with contextlib.suppress(ViewerClosed):
            serve_plants(model, data, arms, directory, after_step=refresh)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--top-angle", type=float, default=0)
    args = parser.parse_args()
    try:
        run(args.directory, args.headless, args.top_angle)
    except FileNotFoundError as error:
        raise SystemExit(
            f"{error} Run 'just setup' and start 'just server' first."
        ) from error
    except KeyboardInterrupt:
        pass
