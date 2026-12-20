"""Standalone SO-101 workbench. Run with just viewer."""

import mujoco
import mujoco.viewer
from so101_model import So101MujocoModelPin, prepare_so101_mujoco_model
from workbench import TIMESTEP, apply_tape, environment


def build_scene(config=None):
    with environment(config) as path:
        scene = mujoco.MjSpec.from_file(str(path))
    model_path = prepare_so101_mujoco_model(So101MujocoModelPin.load())
    arm = mujoco.MjSpec.from_file(str(model_path))
    scene.option = arm.option
    scene.worldbody.add_frame().attach_body(arm.worldbody.first_body(), "arm_", "")
    model = scene.compile()
    apply_tape(model)
    model.opt.timestep = TIMESTEP
    data = mujoco.MjData(model)

    # Match position targets to the starting pose so the servos hold the arm up.
    for name, angle in {
        "shoulder_lift": -0.45,
        "elbow_flex": 0.35,
        "wrist_flex": 0.5,
        "gripper": 0.5,
    }.items():
        data.joint("arm_" + name).qpos[0] = angle
        data.actuator("arm_" + name).ctrl[0] = angle
    mujoco.mj_forward(model, data)
    return model, data


if __name__ == "__main__":
    mujoco.viewer.launch(*build_scene(), show_left_ui=False)
