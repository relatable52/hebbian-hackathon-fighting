#!/usr/bin/env python3
"""SO-101 wrist vision and head pinch in MuJoCo only. No server or motor connection."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "rua/examples/mujoco_sim"
if __name__ == "__main__" and Path(sys.prefix) != FIXTURE / ".venv":
    python = FIXTURE / ".venv/bin/python"
    if not python.exists():
        sys.exit("Run ./setup.sh to install the SO-101 simulator.")
    os.execv(python, [str(python), "-u", __file__, *sys.argv[1:]])

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(FIXTURE))
import numpy as np
from mujoco_runtime import mujoco as mj
from PIL import Image
from so101_model import So101MujocoModelPin
from key_servo import KeyServo

# Example dimensions only. Everything in the physics scene uses metres.
SUPPORT = 0.040
THICKNESS = 0.003
TOP = SUPPORT + THICKNESS
OBSERVE = {
    "faces": [0, 0.24541, -0.24305, 1.10899, -1.522, 0.36],
    "edges": [0.00461, -0.54997, 0.54716, 1.47361, -1.51752, 0.45],
}
HEAD_X = {"faces": 0.370, "edges": 0.200}
PAD_DEPTH = 0.009  # distance back from the tool frame to the pad centre
PAD_THICKNESS = 0.004
FIXED_SURFACE = 0.005
MOVING_SURFACE = 0.00465


def add_pads(spec):
    """Hypothetical 4 mm liners fixed to the two finger meshes, in their local frames."""
    # At zero jaw angle, tool X points into the fixed finger. Tool Z
    # points out of the hand. The two finger links have different axes.
    half = PAD_THICKNESS / 2
    pad = dict(type=mj.mjtGeom.mjGEOM_BOX, rgba=[0.96, 0.45, 0.08, 1],
               mass=0.0005, priority=1, solref=[0.005, 1])
    spec.body("gripper_link").add_geom(
        name="bottom_pad", size=[half, 0.005, 0.0055],
        pos=[-0.000777 - FIXED_SURFACE + half, 0.000848, -0.106683 + PAD_DEPTH], **pad)
    spec.body("moving_jaw_so101_v1_link").add_geom(
        name="top_pad", size=[half, 0.0055, 0.005],
        pos=[-0.020977 + MOVING_SURFACE - half, -0.083283 + PAD_DEPTH, 0.017952], **pad)


def scene(lateral_mm, angle_deg, grasp, padded, servo=False):
    model_path = So101MujocoModelPin.load().model_path
    if not model_path.is_file():
        raise RuntimeError("Run ./so101 --headless to prepare the pinned MuJoCo model.")
    spec = mj.MjSpec.from_file(str(model_path))
    if padded:
        add_pads(spec)
    head_x = HEAD_X[grasp]
    spec.option.timestep = 0.001
    world = spec.worldbody
    spec.body("wrist_camera_board_link").add_camera(
        name="wrist", pos=[0, 0, 0.016], quat=[0, 1, 0, 0], fovy=75)
    spec.site("gripper_frame").rgba = [0, 0, 0, 0]
    world.add_light(pos=[0.3, 0.4, 0.6], dir=[-0.1, -0.4, -0.8], castshadow=False)
    world.add_geom(name="table", type=mj.mjtGeom.mjGEOM_PLANE, size=[0.5, 0.5, 0.01],
                   rgba=[0.85, 0.87, 0.90, 1])
    box = mj.mjtGeom.mjGEOM_BOX
    world.add_geom(name="support", type=box, size=[0.032, 0.025, SUPPORT/2], priority=1,
                   solref=[0.005, 1], pos=[head_x + 0.0465, 0, SUPPORT/2], rgba=[0.9, 0.92, 0.95, 1])
    half = math.radians(angle_deg) / 2
    key = world.add_body(name="key", pos=[head_x, lateral_mm/1000, SUPPORT + THICKNESS/2],
                         quat=[math.cos(half), 0, 0, math.sin(half)])
    key.add_freejoint()
    metal = [0.02, 0.36, 0.42, 1]
    # Finite pad contact can resist twisting. The friction and compliance
    # below are simulation assumptions, not identified hardware parameters.
    key.add_geom(name="head", type=box, size=[0.010, 0.015, THICKNESS/2], rgba=metal,
                 mass=0.007, priority=1, solref=[0.005, 1], condim=4, friction=[1, 0.004, 0.0001])
    key.add_geom(name="blade", type=box, size=[0.025, 0.005, THICKNESS/2], rgba=metal,
                 pos=[0.035, 0, 0], mass=0.00555)
    for i in range(3):
        key.add_geom(name=f"tooth{i}", type=box, size=[0.0028, 0.0028, THICKNESS/2], rgba=metal,
                     pos=[0.031 + i*0.010, 0.0048, 0], mass=0.00015,
                     quat=[math.cos(math.pi/8), 0, 0, math.sin(math.pi/8)])
    model = spec.compile()
    for i, mesh in enumerate(model.geom_dataid):
        if mesh >= 0 and model.mesh(mesh).name in {"fixed_finger", "moving_finger"}:
            model.geom_rgba[i] = [0.92, 0.93, 0.97, 1]
    model.actuator("gripper").forcerange[:] *= 0.1
    data = mj.MjData(model)
    observation = np.array(OBSERVE[grasp])
    if servo:
        observation[1] -= 0.04  # start about 11 mm above the last observation
    data.qpos[:6] = observation
    mj.mj_forward(model, data)
    data.ctrl[:] = observation + data.qfrc_bias[:6] / model.actuator_gainprm[:, 0]
    mj.mj_step(model, data, nstep=400)
    mj.mj_forward(model, data)
    return model, data


def observe(model, data, renderer, folder, overlay, width, grasp, servo):
    """Recompute the plane mapping from the current simulated wrist pose."""
    frame = folder / "wrist.png"
    plane = folder / "plane.json"
    height = width * 3 // 4
    renderer.update_scene(data, camera="wrist")
    Image.fromarray(renderer.render()).save(frame)
    camera = data.cam("wrist")
    focal = height/2 / math.tan(math.radians(model.camera("wrist").fovy[0]) / 2)

    def mark(x, y):
        delta = np.array([x/1000, y/1000, TOP]) - camera.xpos
        u, v, depth = delta @ camera.xmat.reshape(3, 3)
        return [(width-1)/2 - focal*u/depth, (height-1)/2 + focal*v/depth, x, y]

    station = HEAD_X[grasp] * 1000
    plane.write_text(json.dumps({
        "image_size": [width, height], "key_top_z_mm": TOP*1000,
        "points": [mark(station+x, y) for x in (-20, 68) for y in (-35, 35)],
        "check": mark(station+25, 10),
    }))
    # The project simulator and system OpenCV use different Python versions.
    roi = [str(n*width//640) for n in (174, 10, 292, 256)]
    detector = ["--sim-teal"] if servo else ["--roi", *roi]
    command = [os.getenv("VISION_PYTHON", "python3"), ROOT / "key_pose.py", frame,
               *detector, "--plane", plane, "--overlay", overlay, "--grasp", grasp]
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True, timeout=5)
    return json.loads(result.stdout)


def align_wrist(model, data, capture, width, shift_mm, samples):
    # Finite differences of the rendered head at the reference observation
    # with +0.012 rad pan and +0.015 rad flex. Only valid around OBSERVE.
    scale = width / 320
    centre = (np.array([156., 99.6]) + 0.5) * scale - 0.5
    servo = KeyServo(centre, np.array([[-338, 1], [12, -225]]) * scale, scale=scale)
    while True:
        frame = capture()
        point = frame["image_px"]["head"]
        pose = frame["base_mm"]
        if not 28 < pose["head_width"] < 32 or not 66 < pose["length"] < 74:
            raise ValueError("Unexpected key dimensions during alignment.")
        # The desired image row shifts as the shoulder lowers the camera.
        # Calibrated from the same simulated reference at -0.04 and 0 radians.
        remaining = max(0., OBSERVE["faces"][1] - data.qpos[1])
        adjusted = np.array(point) - [0., 123 * remaining * scale]
        delta = servo.update(adjusted, data.time, data.time, can_finish=remaining < .001)
        error = np.linalg.norm(centre-adjusted)
        print(f"Wrist frame {servo.frames}  error {error:.2f} px  head {pose['head']} mm")
        if delta is None:
            print("WRIST_ALIGNED=1")
            return pose
        if servo.frames == 1 and shift_mm:
            # External disturbance in the test scene, never an input to the controller.
            data.qpos[model.jnt_qposadr[model.body("key").jntadr[0]] + 1] += shift_mm / 1000
            mj.mj_forward(model, data)
        start = data.qpos[:6].copy()
        goal = start.copy()
        goal[[0, 3]] += delta
        goal[1] += min(remaining, .012)
        if np.any(goal < model.jnt_range[:6, 0]) or np.any(goal > model.jnt_range[:6, 1]):
            raise RuntimeError("Servo target outside joint limits.")
        interval = 0.5 if error > 4*scale else 0.2
        for i in range(round(interval / model.opt.timestep)):
            u = min(i * model.opt.timestep / (interval * 0.65), 1.)
            data.ctrl[:] = start + (goal-start) * u*u*(3-2*u)
            data.ctrl[:5] += data.qfrc_bias[:5] / model.actuator_gainprm[:5, 0]
            mj.mj_step(model, data)
            for contact in data.contact:
                pair = {model.geom(contact.geom1).name, model.geom(contact.geom2).name}
                if "support" not in pair or not pair & {"blade", "tooth0", "tooth1", "tooth2"}:
                    raise RuntimeError("Unexpected contact while aligning the wrist.")
            if i % 40 == 0:
                samples.append(("Visual alignment", data.qpos.copy(), 0))
        mj.mj_forward(model, data)


def solve(model, seed, target, rotation):
    """Local Jacobian IK, seeded by the previous solution on this short path."""
    scratch = mj.MjData(model)
    scratch.qpos[:5] = seed[:5]
    site = scratch.site("gripper_frame")
    jac = np.zeros((6, model.nv))
    for _ in range(60):
        mj.mj_fwdPosition(model, scratch)
        current = site.xmat.reshape(3, 3)
        delta = np.cross(current.T, rotation.T).sum(axis=0) / 2
        error = np.r_[target - site.xpos, delta]
        if np.linalg.norm(error[:3]) < 0.00005 and np.linalg.norm(current - rotation) < 0.0002:
            return scratch.qpos[:5].copy()
        mj.mj_jacSite(model, scratch, jac[:3], jac[3:], site.id)
        update = np.linalg.lstsq(jac[:, :5], error, rcond=None)[0]
        scratch.qpos[:5] = np.clip(scratch.qpos[:5] + np.clip(update, -0.1, 0.1),
                                  *model.jnt_range[:5].T)
    raise RuntimeError("Cannot reach this pose with the jaws aligned.")


def clearance(model, data):
    # Lowest corner of any part of the key above the support, including rotation.
    def bottom(name):
        geom = data.geom(name)
        return geom.xpos[2] - abs(geom.xmat.reshape(3, 3)[2]) @ model.geom(name).size
    return min(map(bottom, ("head", "blade", "tooth0", "tooth1", "tooth2"))) - SUPPORT


def face_target(data, head, blade, padded):
    """Line up the horizontal wrist with the free end of the head."""
    # The SO-101 has no independent wrist yaw. The shoulder fixes the
    # horizontal reach direction. Include the tool's 0.67 mm lateral offset.
    delta = head[:2] - data.joint("shoulder_pan").xanchor[:2]
    yaw = math.atan2(delta[1], delta[0]) - math.asin(0.000673 / np.linalg.norm(delta))
    forward = np.array([math.cos(yaw), math.sin(yaw), 0])
    if forward @ blade < math.cos(math.radians(13)):
        raise RuntimeError("The free end must face the shoulder for a horizontal insertion.")
    down = np.array([0., 0., -1.])
    rotation = np.column_stack([down, np.cross(forward, down), forward])
    # At contact, the lower pad surface sits at the underside of the head.
    target = head + forward * PAD_DEPTH
    target[2] += FIXED_SURFACE - (PAD_THICKNESS if padded else 0) - THICKNESS
    return target, rotation


def pick(model, data, pose, grasp, padded, samples=None):
    if not 28 < pose["head_width"] < 32 or not 66 < pose["length"] < 74:
        raise RuntimeError("Unexpected key dimensions for this simulation.")
    angle = math.radians(pose["head_to_tip_deg"])
    blade = np.array([math.cos(angle), math.sin(angle), 0])
    head = np.r_[pose["head"], pose["key_top_z_mm"]] / 1000
    if grasp == "faces":
        target, rotation = face_target(data, head, blade, padded)
    else:
        closing = np.array([-blade[1], blade[0], 0])
        rotation = np.column_stack([closing, blade, [0, 0, -1]])
        target = head + closing * (pose["head_width"]/2000 - FIXED_SURFACE + 0.001)
        target[2] -= THICKNESS + 0.009
    previous = data.qpos[:6].copy()
    samples = [] if samples is None else samples
    names = [model.geom(i).name or (model.mesh(mesh).name if mesh >= 0 else f"geom {i}")
             for i, mesh in enumerate(model.geom_dataid)]
    pads = {"bottom_pad", "top_pad"} if padded else {"fixed_finger", "moving_finger"}

    def move(label, seconds, rise=None, jaw=None, gripping=False, back=0, via=None):
        nonlocal previous
        goal = previous.copy()
        if via is not None:
            goal[:5] = via
        elif rise is not None:
            xyz = target + [0, 0, rise] - back * rotation[:, 2]
            goal[:5] = solve(model, previous, xyz, rotation)
        if jaw is not None:
            goal[5] = jaw
        dt = model.opt.timestep
        for i in range(round((seconds + 0.4)/dt)):
            u = min(i*dt/seconds, 1)
            data.ctrl[:] = previous + (goal-previous) * (u*u*(3-2*u))
            data.ctrl[:5] += data.qfrc_bias[:5] / model.actuator_gainprm[:5, 0]
            mj.mj_step(model, data)
            contacts = set()
            for contact in data.contact:
                pair = {names[contact.geom1], names[contact.geom2]}
                if "head" in pair and pair & pads:
                    if grasp == "faces":
                        up = data.geom("head").xmat.reshape(3, 3)[:, 2]
                        side = 1 if pair & {"top_pad", "moving_finger"} else -1
                        distance = (contact.pos - data.geom("head").xpos) @ up
                        if side * distance < THICKNESS/4 or abs(contact.frame[:3] @ up) < 0.9:
                            raise RuntimeError("A finger hit the edge instead of the flat face.")
                    contacts.update(pair & pads)
                elif "support" not in pair or not pair & {"blade", "tooth0", "tooth1", "tooth2"}:
                    raise RuntimeError(f"Unexpected contact during {label}: {sorted(pair)}")
            if gripping and contacts != pads:
                raise RuntimeError("Lost the two-sided grip on the key head.")
            if i % 40 == 0:
                samples.append((label, data.qpos.copy(), len(contacts)))
        previous = goal
        print(f"{label:15}  contacts {len(contacts)}  lowest clearance {clearance(model, data)*1000:.1f} mm")
        return contacts

    move("Observe", 0.4)
    if grasp == "faces":
        # Fold back before turning the tool horizontal. Rotating directly
        # at the observation point sweeps the fingertips into the stand.
        move("Turn wrist", 2.0, via=[0, -0.28, 1.15, -0.45, 0.049], jaw=0.18)
        move("Align", 1.8, rise=-0.0035, back=0.030)
        move("Slide under", 1.6, rise=-0.0035)
        move("Seat lower pad", 0.8, rise=0)
    else:
        move("Approach", 1.0, rise=0.034)
        move("Lower", 1.5, rise=0)
    if move("Pinch head", 1.2, jaw=0 if grasp == "faces" else 0.22) != pads:
        raise RuntimeError("Both fingers must touch the head before lifting.")
    move("Test lift", 0.8, rise=0.012, gripping=True)
    if clearance(model, data) < 0.002:
        raise RuntimeError("Blade did not clear the support during the test lift.")
    move("Lift", 1.0, rise=0.035, gripping=True)
    move("Hold", 1.0, gripping=True)
    if clearance(model, data) < 0.020:
        raise RuntimeError("Key did not stay clear of the support.")
    print("SIMULATED_PICKUP_VERIFIED=1")
    return samples


def video(path, model, data, samples, overlay, grasp):
    """Replay measured simulator states next to the last wrist detection."""
    import imageio_ffmpeg
    from PIL import ImageDraw, ImageFont

    def font(size):
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default(size=size)

    small, medium, large = map(font, (18, 23, 39))
    background = Image.new("RGB", (1280, 720), "#0e1b27")
    draw = ImageDraw.Draw(background)
    draw.text((914, 38), "SO-101    /    MUJOCO SIMULATION", "#72dcd1", small)
    faces = grasp == "faces"
    draw.text((914, 88), "Flat-face pinch" if faces else "Edge pinch", "white", large)
    with Image.open(overlay) as wrist:
        background.paste(wrist.resize((340, 255)), (914, 165))
    draw.text((914, 435), "Last wrist detection", "#bed2e1", small)
    if faces:
        draw.text((914, 467), "Orange pads   /   4 mm each", "#ffab63", small)
    cam = mj.MjvCamera()
    cam.lookat[:] = [0.214, 0, 0.071]
    cam.distance, cam.elevation, cam.azimuth = 0.225, -24, 141
    model.vis.global_.offwidth, model.vis.global_.offheight = 884, 720
    model.vis.headlight.ambient[:] = [0.36] * 3
    # Increase table contrast in the replay so the white support is visible.
    model.geom("table").rgba[:] = [0.32, 0.42, 0.53, 1]
    model.geom("table").size[:2] = [2, 2]

    def change(t, start, end):
        u = np.clip((t-start) / (end-start), 0, 1)
        return u*u*(3-2*u)

    encoder = imageio_ffmpeg.write_frames(str(path), background.size, fps=25, codec="libx264",
                                          quality=8, output_params=["-movflags", "+faststart"])
    with mj.Renderer(model, 720, 884) as renderer:
        next(encoder)
        try:
            for index, (label, joints, contacts) in enumerate(samples):
                if faces:
                    # Show the gap from the side during insertion, then
                    # rotate the view above the key to see the exposed blade.
                    t = index / len(samples)
                    approach = change(t, 0.16, 0.43)
                    turn = change(t, 0.71, 0.97)
                    cam.azimuth = 270
                    cam.elevation = -32 + 24*approach - 56*turn
                    cam.distance = 0.315 - 0.138*approach - 0.018*turn
                    cam.lookat[:] = [0.339 + 0.042*approach, 0, 0.061 - 0.015*approach + 0.027*turn]
                data.qpos[:] = joints
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                frame = background.copy()
                frame.paste(Image.fromarray(renderer.render()))
                draw = ImageDraw.Draw(frame)
                draw.text((914, 508), label, "white", large)
                draw.text((914, 590), f"Fingers on head     {contacts} / 2", "#bed2e1", medium)
                gap = max(0, clearance(model, data) * 1000)
                draw.text((914, 634), f"Key clearance      {gap:.1f} mm", "#72dcd1", medium)
                encoder.send(frame.tobytes())
        finally:
            encoder.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grasp", choices=OBSERVE, default="faces",
                        help="Pinch top and bottom faces (default) or opposite edges")
    parser.add_argument("--bare", action="store_true", help="Try the face grasp without the two 4 mm liners")
    parser.add_argument("--lateral-mm", type=float, default=0, help="Offset the simulated key in Y (±8 mm)")
    parser.add_argument("--angle-deg", type=float, default=0, help="Rotate the simulated key about its head (±10°)")
    parser.add_argument("--width", type=int, choices=[320, 640], default=320, help="Wrist frame width in pixels")
    parser.add_argument("--servo", action="store_true", help="Use wrist feedback for face-pinch alignment")
    parser.add_argument("--shift-mm", type=float, default=0,
                        help="Move the simulated key sideways after the first servo frame")
    parser.add_argument("--overlay", type=Path, help="Save the simulated observation and detected grasp")
    parser.add_argument("--video", type=Path, help="Render the simulated lift to an MP4")
    args = parser.parse_args()
    if not -8 <= args.lateral_mm <= 8:
        parser.error("Offset must be within ±8 mm.")
    if not -10 <= args.angle_deg <= 10:
        parser.error("Rotation must be within ±10°.")
    if args.grasp == "edges" and args.bare:
        parser.error("--bare applies only to the face pinch.")
    if args.servo and args.grasp != "faces":
        parser.error("Use --servo with the face grasp.")
    if args.shift_mm and (not args.servo or not -8 <= args.lateral_mm + args.shift_mm <= 8):
        parser.error("Use --shift-mm with --servo and a final lateral offset within ±8 mm.")
    padded = args.grasp == "faces" and not args.bare
    print(f"Simulated grip: {args.grasp}, " + ("4 mm liner on each finger" if padded else "original fingers"))
    model, data = scene(args.lateral_mm, args.angle_deg, args.grasp, padded, args.servo)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        overlay = args.overlay or folder / "overlay.png"
        samples = []

        with mj.Renderer(model, args.width * 3 // 4, args.width) as renderer:
            def capture():
                return observe(model, data, renderer, folder, overlay, args.width, args.grasp, args.servo)

            if args.servo:
                pose = align_wrist(model, data, capture, args.width, args.shift_mm, samples)
            else:
                pose = capture()["base_mm"]
        print("Wrist estimate (mm, degrees)", pose)
        samples = pick(model, data, pose, args.grasp, padded, samples)
        if args.video:
            video(args.video, model, data, samples, overlay, args.grasp)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
