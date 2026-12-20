"""Run the RUA SO-101 simulator with a live MuJoCo viewer or capture a demo."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event

import numpy as np
from arm_config import ArmConfig, load_server_arms
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    JobGripper, JobJointsGoal, JobMove, JobRunCompleted,
)
from scene import build_scene, mujoco, overview_camera
from settings import MujocoSettings

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "rua/examples/mujoco_sim"
SERVER = ROOT / "rua/target/debug/hebbian-rua-server"


@contextmanager
def process(command, log, **options):
    with log.open("w") as output:
        child = subprocess.Popen(
            command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True, **options,
        )
        try:
            yield child
        except Exception:
            print(log.read_text()[-2000:], file=sys.stderr)
            raise
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


@contextmanager
def simulation():
    # The OS assigns a fresh loopback port. Only connect to the server we started.
    with tempfile.TemporaryDirectory(prefix="so101-") as tmp, ExitStack() as stack:
        work = Path(tmp)
        log = work / "server.log"
        command = [
            SERVER, "serve", "--config", ROOT / "config/server.json",
            "--configuration-directory", ROOT / "config",
            "--local-only-no-remote-cameras", "--disable-camera-forwarding",
            "--http-address", "127.0.0.1:0", "--media-address", "127.0.0.1:0",
            "--work-directory", work, "--recordings-directory", work / "recordings",
            "--trace-directory", work / "traces",
        ]
        env = os.environ | {"RUA_WORKSPACE_DATABASE": str(work / "workspaces.db")}
        server = stack.enter_context(process(command, log, env=env))
        deadline = time.monotonic() + 30
        while True:
            address = next((line.split()[-1] for line in log.read_text().splitlines()
                            if line.startswith("HTTP on http://127.0.0.1:")), None)
            if address and (work / "arm.plant.sock").is_socket() and (work / ".simulator-arms.json").is_file():
                break
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("RUA could not start its simulated arm")
            time.sleep(0.05)
        print(f"SO-101 simulation at {address}")
        configs = load_server_arms(work)
        if list(configs) != ["arm"] or configs["arm"].sim_plant is None:
            raise RuntimeError("Expected one simulated arm")
        gripper = json.loads((work / "arm.json").read_text())["gripper"]
        plant = stack.enter_context(process(
            [sys.executable, FIXTURE / "run.py", "--socket-directory", work],
            work / "plant.log",
        ))
        yield address, configs, gripper, plant


def demo_steps():
    # Arm targets are radians in the single SO-101 profile's joint order.
    def move(joints, opening):
        return JobMove(goal=JobJointsGoal(joints=joints), gripper_opening=opening,
                       max_joint_speed=1.35)

    return [
        move([0, -1.00, 0.75, 0.85, -1.55], 0.15),
        move([-0.65, -0.60, 0.30, 0.90, -0.95], 0.88),
        move([-0.65, -0.45, 0.55, 0.95, -0.95], 0.88),
        JobGripper(gripper_opening=0.05),
        move([0.55, -0.70, 0.12, 1.02, -1.90], 0.05),
        move([0.55, -0.50, 0.52, 0.85, -1.90], 0.05),
        JobGripper(gripper_opening=0.85),
        move([0, -0.80, 0.45, 0.93, -1.55], 0.55),
    ]


async def run_demo(arm):
    result = await arm.run_job(demo_steps(), purpose="SO-101 reach and gripper demo")
    if not isinstance(result.phase, JobRunCompleted):
        raise RuntimeError(f"Motion failed: {result.phase}")
    state = await arm.state()
    print("Demo completed. Tool XYZ in mm", np.round(np.array(state.tool.position) * 1000, 1))


def camera(configs):
    cam = overview_camera(configs)
    cam.lookat[:] = [0.13, 0, 0.157]
    # Look from the +X, +Y quadrant so both horizontal arrows face the viewer.
    cam.distance, cam.azimuth, cam.elevation = 0.67, 236, -28
    return cam


def draw_base_frame(scene, data):
    """Append the SO-101 base axes to a visual scene, outside the physics model."""
    base = data.body("arm_base_link")
    origin = base.xpos
    axes = base.xmat.reshape(3, 3).T  # Local axes are columns of the world rotation.
    colors = [(1, 0.08, 0.06), (0.10, 1, 0.22), (0.12, 0.42, 1)]
    for name, axis, color in zip("XYZ", axes, colors, strict=True):
        arrow = scene.geoms[scene.ngeom]
        kind = mujoco.mjtGeom.mjGEOM_ARROW
        mujoco.mjv_initGeom(arrow, kind, np.zeros(3), origin, np.eye(3).ravel(),
                            np.array([*color, 1], dtype=np.float32))
        mujoco.mjv_connector(arrow, kind, 0.004, origin, origin + 0.14 * axis)
        # MuJoCo 4.1's classic renderer draws the arrow to half its Z size.
        arrow.size[2] *= 2
        arrow.emission = 0.4
        arrow.castshadow = 0
        scene.ngeom += 1

        label = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(label, mujoco.mjtGeom.mjGEOM_LABEL, np.zeros(3),
                            origin + 0.165 * axis, np.eye(3).ravel(), np.ones(4, dtype=np.float32))
        label.label = "+" + name
        scene.ngeom += 1


def open_viewer(model, data, cam, *, manual=False, on_key=None):
    import glfw
    import mujoco.viewer as gui

    if not glfw.init():
        raise RuntimeError("No display available. Run ./so101 --headless or ./so101 --video demo.mp4")
    viewer = gui.launch_passive(
        model, data, show_left_ui=False, show_right_ui=manual, key_callback=on_key,
    )
    with viewer.lock():
        viewer.cam.lookat[:] = cam.lookat
        viewer.cam.distance = cam.distance
        viewer.cam.azimuth = cam.azimuth
        viewer.cam.elevation = cam.elevation
        draw_base_frame(viewer.user_scn, data)
    return viewer


async def simulate(args):
    samples = []
    with simulation() as (url, configs, gripper, plant), ExitStack() as stack:
        # The fixture owns physics. This second scene displays measured joint
        # feedback so rendering can never block the controller's 50 Hz loop.
        model, data = build_scene(configs, MujocoSettings())
        cam = camera(configs)
        closed = gripper["closed_radians"]
        span = gripper["open_radians"] - closed
        indices = [model.joint(f"arm_{name}").qposadr[0] for name in configs["arm"].driven_joints]
        replay = Event()
        replay.set()
        viewer = None
        if not (args.headless or args.video):
            import glfw

            def on_key(key):
                if key == glfw.KEY_ENTER:
                    replay.set()

            viewer = stack.enter_context(open_viewer(model, data, cam, on_key=on_key))
        async with RuaClient(url) as client:
            arm = client.arm("arm")
            await client.wait_for_state(lambda s: bool(s.arms and s.arms[0].measured_joints))
            async with client.session(record=False):
                enabled = await arm.enable()
                if not enabled.completed:
                    raise RuntimeError(f"Could not enable simulation: {enabled}")
                job = None
                start = None
                while viewer is None or viewer.is_running():
                    if plant.poll() is not None:
                        raise RuntimeError("MuJoCo stopped unexpectedly")
                    if replay.is_set() and job is None:
                        replay.clear()
                        if viewer:
                            viewer.set_texts((None, None, "SO-101   /   RUA + MuJoCo", ""))
                        job = asyncio.create_task(run_demo(arm))
                    state = await arm.state()
                    if state.fault or state.sampled_unix_nano is None or state.gripper_opening is None:
                        raise RuntimeError(state.fault or "Incomplete feedback from the simulated arm")
                    stamp = int(state.sampled_unix_nano.root)
                    if start is None:
                        start = stamp
                    data.time = (stamp - start) / 1e9
                    data.qpos[indices] = [*state.measured_joints, closed + span * state.gripper_opening]
                    if viewer:
                        mujoco.mj_forward(model, data)
                        viewer.sync()
                    if args.video and (not samples or data.time > samples[-1][0]):
                        samples.append((data.time, data.qpos.copy()))
                    if job is not None and job.done():
                        await job
                        if not viewer:
                            break
                        job = None
                        viewer.set_texts((None, None, "SO-101   /   Enter to repeat", ""))
                    await asyncio.sleep(0.08 if job is None else 0.02)
                if job is not None and not job.done():
                    job.cancel()
                    await asyncio.gather(job, return_exceptions=True)
    if args.video:
        write_video(args.video, model, data, cam, samples)


def write_video(path, model, data, cam, samples):
    import imageio_ffmpeg

    times, poses = zip(*samples)
    fps = 25
    print(f"Rendering {len(times)} measured samples over {times[-1]:.2f} s")
    frames = np.arange(0, times[-1] + 0.5, 1 / fps)
    positions = np.column_stack([np.interp(frames, times, axis) for axis in zip(*poses)])
    width, height = 1280, 720
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    model.vis.quality.shadowsize = 2048
    encoder = imageio_ffmpeg.write_frames(
        str(path), (width, height), fps=fps, codec="libx264", quality=8,
        output_params=["-movflags", "+faststart"],
    )
    with mujoco.Renderer(model, height, width) as renderer:
        next(encoder)
        try:
            for pose in positions:
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                draw_base_frame(renderer.scene, data)
                encoder.send(renderer.render())
        finally:
            encoder.close()
    print(f"Wrote {path}")


def manual():
    raw = subprocess.check_output([
        SERVER, "config", "--profile", FIXTURE / "profiles/single.toml",
        "--arm", "arm", "--urdf-limits",
    ], cwd=ROOT)
    configs = {"arm": ArmConfig.model_validate_json(raw)}
    model, data = build_scene(configs, MujocoSettings())
    data.ctrl[:] = data.qpos[:] = [0, -0.8, 0.45, 0.93, -1.55, 0.8]
    with open_viewer(model, data, camera(configs), manual=True) as viewer:
        viewer.set_texts((None, None, "SO-101   /   Expand Control to move the arm", ""))
        deadline = time.monotonic()
        while viewer.is_running():
            mujoco.mj_step(model, data, nstep=4)
            viewer.sync()
            deadline = max(deadline + 4 * model.opt.timestep, time.monotonic())
            time.sleep(max(0, deadline - time.monotonic()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="Run the RUA demo once without a window")
    mode.add_argument("--video", type=Path, metavar="FILE.mp4", help="Record the simulated motion offline")
    mode.add_argument("--manual", action="store_true", help="Use the MuJoCo actuator sliders directly")
    args = parser.parse_args()
    if args.manual:
        manual()
    else:
        asyncio.run(simulate(args))
