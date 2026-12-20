"""Contact-driven slide and pickup demo using the SO-101 MuJoCo actuators."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
if __package__:
    from .key_sim import camera_snapshot, contact_geom_name, key_contact_geoms, key_state, mujoco, standalone_scene
else:
    from key_sim import camera_snapshot, contact_geom_name, key_contact_geoms, key_state, mujoco, standalone_scene


ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_FORCE_FRACTION = 0.1  # SO-101 soft-gripper profile
SLIDE_PITCH_DEG = 55.
SLIDE_ROLL_DEG = -25.
THIN_KEY_CLOSED_RAD = -0.12  # Within the pinned model's -0.1745 rad joint stop.
VIDEO_FPS = 20


def top_bottom_tool_rotation(position, pan_origin, wrist_roll_deg, wrist_pitch_deg=SLIDE_PITCH_DEG):
    """Reachable radial approach orientation for the five-joint SO-101."""
    relative = np.asarray(position) - np.asarray(pan_origin)
    yaw = np.arctan2(relative[1], relative[0])
    pitch, roll = np.deg2rad([wrist_pitch_deg, wrist_roll_deg])
    heading = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.],
        [np.sin(yaw), np.cos(yaw), 0.],
        [0., 0., 1.],
    ])
    approach = np.array([
        [np.sin(pitch), 0., np.cos(pitch)],
        [0., -1., 0.],
        [np.cos(pitch), 0., -np.sin(pitch)],
    ])
    wrist_roll = np.array([
        [np.cos(roll), -np.sin(roll), 0.],
        [np.sin(roll), np.cos(roll), 0.],
        [0., 0., 1.],
    ])
    return heading @ approach @ wrist_roll


class VideoRecorder:
    """Two simultaneous MuJoCo views and real simulation-time annotations."""

    def __init__(self, model, directory, *, fps=VIDEO_FPS):
        from PIL import ImageFont

        self.directory = directory
        self.width, self.height = 640, 480
        self.fps = fps
        self.renderer = mujoco.Renderer(model, self.height, self.width)
        self.cameras = []
        for lookat, distance, azimuth, elevation in (
            ([0.15, 0.02, 0.11], 0.70, 135, -28),
            ([0.225, 0., 0.075], 0.35, 100, -15),
        ):
            camera = mujoco.MjvCamera()
            camera.lookat[:] = lookat
            camera.distance = distance
            camera.azimuth, camera.elevation = azimuth, elevation
            self.cameras.append(camera)
        self.font = ImageFont.load_default(size=17)
        self.process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                "-pixel_format", "rgb24", "-video_size", f"{2*self.width}x{self.height}",
                "-framerate", str(fps), "-i", "-", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(directory / "robot_pickup.mp4"),
            ],
            stdin=subprocess.PIPE,
        )

    def frame(self, model, data, phase, checkpoint=None):
        from PIL import Image, ImageDraw

        snapshot = camera_snapshot(model, data)
        image = Image.new("RGB", (2 * self.width, self.height))
        for i, camera in enumerate(self.cameras):
            self.renderer.update_scene(snapshot, camera=camera)
            image.paste(Image.fromarray(self.renderer.render()), (i * self.width, 0))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 32), fill=(16, 27, 39))
        draw.text((12, 7), f"{data.time:05.2f} s  |  {phase}", font=self.font, fill="white")
        state = key_state(model, snapshot)
        draw.text(
            (self.width + 12, 7),
            f"Key X {1000*state['position_m'][0]:.1f} mm   Z {1000*state['position_m'][2]:.1f} mm",
            font=self.font, fill="white",
        )
        if checkpoint is not None:
            image.save(self.directory / f"{checkpoint}.png")
        else:
            self.process.stdin.write(image.tobytes())

    def close(self):
        try:
            self.process.stdin.close()
            if self.process.wait() != 0:
                raise RuntimeError("Failed to encode simulation video")
        finally:
            self.renderer.close()


class PickupTrial:
    def __init__(self, model, data, recorder=None, *, arm_prefix="arm_", stop_on_fixture_contact=False,
                 pickup_origin_xy=None, gripper_force_fraction=GRIPPER_FORCE_FRACTION,
                 wrist_roll_deg=SLIDE_ROLL_DEG):
        self.model, self.data = model, data
        self.recorder = recorder
        self.arm_prefix = arm_prefix
        self.stop_on_fixture_contact = stop_on_fixture_contact
        self.pickup_origin_xy = pickup_origin_xy
        self.wrist_roll_deg = wrist_roll_deg
        self.fixed_finger = arm_prefix + "fixed_finger"
        self.moving_finger = arm_prefix + "moving_finger"
        self.fingers = {self.fixed_finger, self.moving_finger}
        joints = [model.joint(arm_prefix + name) for name in ARM_JOINTS]
        self.qadr = np.array([joint.qposadr[0] for joint in joints])
        self.dadr = np.array([joint.dofadr[0] for joint in joints])
        self.lower = np.array([joint.range[0] for joint in joints])
        self.upper = np.array([joint.range[1] for joint in joints])
        self.actuators = np.array([model.actuator(arm_prefix + name).id for name in ARM_JOINTS])
        self.gripper = model.actuator(arm_prefix + "gripper").id
        model.actuator_forcerange[self.gripper] *= gripper_force_fraction
        self.tool_id = model.site(arm_prefix + "gripper_frame").id
        self.ik_data = mujoco.MjData(model)
        self.pan_origin = data.joint(arm_prefix + "shoulder_pan").xanchor.copy()
        self.geom_names = [contact_geom_name(model, i) for i in range(model.ngeom)]
        base = model.body(arm_prefix + "base_link").id
        descendants = {base}
        for body in range(base + 1, model.nbody):
            if model.body_parentid[body] in descendants:
                descendants.add(body)
        self.moving_arm_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] in descendants - {base}}
        self.key_geom = model.geom("key_visual").id
        mesh = model.mesh(model.geom(self.key_geom).dataid[0])
        self.key_vertices = model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]]
        self.surface_height = data.site("platform_edge").xpos[2]
        self.phase = "Initial placement"
        self.steps = 0
        self.telemetry = []
        self.checkpoints = {}
        self.fixture_contacts = {}
        self.hold_steps = 0
        self.dual_contact_steps = 0
        self.opposed_face_steps = 0
        self.min_hold_clearance = np.inf
        self.slide_steps = 0
        self.upper_contact_steps = 0
        self.upper_face_steps = 0
        self.lower_contacts_before_close = 0
        self.closing_started = False

    def solve_tool_ik(self, position, *, rotation=None, initial_q=None):
        """Damped least-squares IK on a copy; only actuator targets move the arm."""
        model, probe = self.model, self.ik_data
        probe.qpos[:] = self.data.qpos
        q = np.clip(self.data.ctrl[self.actuators] if initial_q is None else initial_q, self.lower, self.upper)
        # The fixed finger faces up and the moving finger opens below it.
        # Pitch down so the open lower jaw retracts clear of the platform
        # edge; roll away from the SO-101 wrist's rotation stop.
        target_quat = np.empty(4)
        if rotation is None:
            rotation = top_bottom_tool_rotation(position, self.pan_origin, self.wrist_roll_deg)
        mujoco.mju_mat2Quat(target_quat, rotation.ravel())
        current_quat, orientation_error = np.empty(4), np.empty(3)
        jac_pos = np.zeros((3, model.nv))
        jac_rot = np.zeros_like(jac_pos)
        for _ in range(150):
            probe.qpos[self.qadr] = q
            mujoco.mj_fwdPosition(model, probe)
            tool = probe.site(self.tool_id)
            mujoco.mju_mat2Quat(current_quat, tool.xmat)
            mujoco.mju_subQuat(orientation_error, target_quat, current_quat)
            rotation_error = tool.xmat.reshape(3, 3) @ orientation_error
            position_error = np.asarray(position) - tool.xpos
            if np.linalg.norm(position_error) < 0.00015 and np.linalg.norm(rotation_error) < 0.003:
                return q
            mujoco.mj_jacSite(model, probe, jac_pos, jac_rot, self.tool_id)
            jac = np.vstack((jac_pos[:, self.dadr], 0.1 * jac_rot[:, self.dadr]))
            error = np.r_[position_error, 0.1 * rotation_error]
            delta = np.linalg.solve(jac.T @ jac + 0.001**2 * np.eye(5), jac.T @ error)
            delta *= min(1., 0.2 / max(np.max(np.abs(delta)), 0.001))
            q = np.clip(q + delta, self.lower, self.upper)
        raise RuntimeError(f"Could not reach top/bottom tool pose {position}")

    def key_clearance(self):
        geom = self.data.geom(self.key_geom)
        height = self.key_vertices @ geom.xmat.reshape(3, 3)[2] + geom.xpos[2]
        return float(np.min(height) - self.surface_height)

    def step(self):
        mujoco.mj_step(self.model, self.data)
        self.steps += 1
        contacts = set()
        upper_face = lower_face = False
        for contact in self.data.contact[:self.data.ncon]:
            names = (self.geom_names[contact.geom1], self.geom_names[contact.geom2])
            if any(name.startswith("key_collision_") for name in names):
                contacts.update(name for name in names if not name.startswith("key_collision_"))
                if self.fingers.intersection(names):
                    key = self.data.body("practice_key")
                    local_z = (contact.pos - key.xpos) @ key.xmat.reshape(3, 3)[:, 2]
                    upper_face |= self.fixed_finger in names and local_z > 0.001
                    lower_face |= self.moving_finger in names and local_z < -0.001
            if (any(i in self.moving_arm_geoms for i in contact.geom)
                    and any(name in ("platform_top", "platform_support", "robot_riser", "floor") or name.startswith("lock_") for name in names)):
                pair = " / ".join(sorted(names))
                self.fixture_contacts[pair] = max(self.fixture_contacts.get(pair, 0.), -float(contact.dist))
        if self.stop_on_fixture_contact and self.fixture_contacts:
            raise RuntimeError(f"Pickup stopped on arm/fixture contact: {self.fixture_contacts}")
        if self.phase == "Slide key with upper finger":
            self.slide_steps += 1
            self.upper_contact_steps += int(self.fixed_finger in contacts)
            self.upper_face_steps += int(upper_face)
        if not self.closing_started and self.moving_finger in contacts:
            self.lower_contacts_before_close += 1
        if self.phase == "Hold lifted key":
            self.hold_steps += 1
            self.dual_contact_steps += int(self.fingers <= contacts)
            self.opposed_face_steps += int(upper_face and lower_face)
            self.min_hold_clearance = min(self.min_hold_clearance, self.key_clearance())
        if self.steps % 20 == 0:
            self.telemetry.append({
                "sim_time_s": float(self.data.time),
                "phase": self.phase,
                "tool_position_m": self.data.site(self.tool_id).xpos.tolist(),
                "key_position_m": self.data.body("practice_key").xpos.tolist(),
                "key_quaternion_wxyz": self.data.body("practice_key").xquat.tolist(),
                "joint_positions_radians": np.r_[self.data.qpos[self.qadr], self.data.joint(self.arm_prefix + "gripper").qpos[0]].tolist(),
                "joint_targets_radians": np.r_[self.data.ctrl[self.actuators], self.data.ctrl[self.gripper]].tolist(),
                "key_contact_geoms": sorted(contacts),
                "upper_face_contact": bool(upper_face),
                "lower_face_contact": bool(lower_face),
            })
        if self.recorder is not None:
            fps = getattr(self.recorder, "fps", VIDEO_FPS)
            if self.steps % round(1 / (fps * self.model.opt.timestep)) == 0:
                self.recorder.frame(self.model, self.data, self.phase)

    def wait(self, duration):
        for _ in range(round(duration / self.model.opt.timestep)):
            self.step()

    def move_joints(self, target, duration, grip=None):
        """Smooth servo commands at the scene timestep, with the key unconstrained."""
        initial = self.data.ctrl[self.actuators].copy()
        initial_grip = self.data.ctrl[self.gripper]
        if grip is None:
            grip = initial_grip
        count = round(duration / self.model.opt.timestep)
        for i in range(1, count + 1):
            fraction = i / count
            blend = fraction**2 * (3 - 2 * fraction)
            self.data.ctrl[self.actuators] = initial + blend * (target - initial)
            self.data.ctrl[self.gripper] = initial_grip + blend * (grip - initial_grip)
            self.step()

    def move_tool(self, position, duration, grip=None):
        self.move_joints(self.solve_tool_ik(position), duration, grip)

    def checkpoint(self, name, save_image=False):
        mujoco.mj_forward(self.model, self.data)
        state = key_state(self.model, self.data)
        self.checkpoints[name] = state
        if self.recorder is not None and save_image:
            self.recorder.frame(self.model, self.data, self.phase, checkpoint=name)
        return state

    def slide(self):
        self.wait(1.)
        start = self.checkpoint("initial", True)
        start_x, start_y = self.pickup_origin_xy if self.pickup_origin_xy is not None else start["position_m"][:2]
        press_x, press_y = start_x - 0.025, start_y - 0.007
        top = self.surface_height
        edge_x = self.data.site("platform_edge").xpos[0]
        goal_x = self.data.site("key_slide_goal").xpos[0]

        self.phase = "Approach with lower finger open"
        self.move_tool([press_x, press_y, top + 0.030], 2.5, 0.85)
        self.wait(0.3)
        self.checkpoint("slide_hover")
        self.phase = "Press upper fixed finger onto key"
        for height in (0.022, 0.015, 0.010, 0.006, 0.003, 0.001, -0.001, -0.003):
            z = top + height
            self.move_tool([press_x, press_y, z], 0.35)
            self.wait(0.12)
            mujoco.mj_forward(self.model, self.data)
            if self.fixed_finger in key_contact_geoms(self.model, self.data):
                break
        else:
            raise RuntimeError("The fixed finger did not reach the key")
        z -= 0.003
        self.move_tool([press_x, press_y, z], 0.25)
        self.wait(0.15)
        self.checkpoint("pressed", True)

        self.phase = "Slide key with upper finger"
        for x in np.arange(press_x - 0.002, goal_x - 0.037, -0.002):
            # Reduce the downward pressure as the bow starts to overhang,
            # keeping it nearly flat on the surface.
            slide_z = z + max(0., edge_x + 0.004 - x) * 0.12
            self.move_tool([x, press_y, slide_z], 0.13)
            if round(x * 1000) % 8 == 6:
                mujoco.mj_forward(self.model, self.data)
            if self.data.body("practice_key").xpos[0] < goal_x + 0.0005:
                break
        else:
            raise RuntimeError("The robot did not slide the key far enough")
        self.checkpoint("slide_complete")
        # Maintain the upper jaw over the bow while easing its pressure.
        # The lower jaw stays open beneath the overhanging edge.
        self.phase = "Key over edge, lower finger open"
        z += 0.0025
        self.move_tool([x, press_y, z], 0.4)
        self.wait(0.25)
        edge = self.checkpoint("at_edge", True)
        if (set(edge["contact_geoms"]) != {"platform_top", self.fixed_finger}
                or not 0.015 <= edge["platform"]["bow_overhang_m"] <= 0.025
                or np.linalg.norm(edge["linear_velocity_m_s"]) > 0.002):
            raise RuntimeError(f"The upper jaw did not hold the key at the pickup edge: {edge}")
        return start, edge, (x, press_y, z)

    def grasp_and_lift(self, pickup_pose):
        # No re-approach or wrist rotation: the upper finger remains on
        # the key while the moving lower finger closes under the bow.
        x, y, z = pickup_pose
        self.phase = "Close lower finger from underneath"
        self.closing_started = True
        for angle in (0.7, 0.5, 0.35, 0.2, 0.1, 0., -0.08, THIN_KEY_CLOSED_RAD):
            self.move_joints(self.data.ctrl[self.actuators].copy(), 0.45, grip=angle)
            self.wait(0.15)
            mujoco.mj_forward(self.model, self.data)
        grasp = self.checkpoint("grasped", True)
        if not self.fingers <= set(grasp["contact_geoms"]):
            raise RuntimeError("The key was not contacted by both gripper fingers")

        self.phase = "Lift key"
        for height in (0.008, 0.020, 0.032, 0.042, 0.054, 0.066, 0.078, 0.090):
            self.move_tool([x, y, z + height], 0.4)
            self.wait(0.12)
            mujoco.mj_forward(self.model, self.data)
        self.checkpoint("lifted", True)
        self.phase = "Hold lifted key"
        self.wait(2.0)
        return self.checkpoint("held", True)

    def run(self):
        start, edge, pickup_pose = self.slide()
        held = self.grasp_and_lift(pickup_pose)
        fraction = self.dual_contact_steps / self.hold_steps
        opposed_fraction = self.opposed_face_steps / self.hold_steps
        slide_contact_fraction = self.upper_contact_steps / self.slide_steps
        upper_face_fraction = self.upper_face_steps / self.slide_steps
        clearance = self.key_clearance()
        self.min_hold_clearance = min(self.min_hold_clearance, clearance)
        if (not self.fingers <= set(held["contact_geoms"])
                or "platform_top" in held["contact_geoms"]
                or clearance < 0.01
                or self.min_hold_clearance < 0.01
                or fraction < 0.95
                or opposed_fraction < 0.95
                or slide_contact_fraction < 0.8
                or upper_face_fraction < 0.8
                or self.lower_contacts_before_close
                or self.fixture_contacts
                or any(warning.number for warning in self.data.warning)):
            raise RuntimeError(
                f"Key pickup did not remain stable: {held}; fixture contacts: {self.fixture_contacts}"
            )
        return {
            "success": True,
            "slide_upper_finger_contact_fraction": slide_contact_fraction,
            "slide_upper_face_contact_fraction": upper_face_fraction,
            "lower_finger_contacts_before_closing": self.lower_contacts_before_close,
            "gripper_close_target_rad": THIN_KEY_CLOSED_RAD,
            "slide_distance_m": start["position_m"][0] - edge["position_m"][0],
            "bow_overhang_at_edge_m": edge["platform"]["bow_overhang_m"],
            "key_center_lift_m": held["position_m"][2] - edge["position_m"][2],
            "key_clearance_above_platform_m": clearance,
            "minimum_hold_clearance_m": self.min_hold_clearance,
            "hold_duration_s": self.hold_steps * self.model.opt.timestep,
            "dual_finger_contact_fraction": fraction,
            "opposing_face_contact_fraction": opposed_fraction,
            "arm_fixture_contact_penetration_m": self.fixture_contacts,
            "final_key_contacts": held["contact_geoms"],
            "checkpoints": self.checkpoints,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true", help="Render an MP4 and phase snapshots with ffmpeg")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model, data = standalone_scene()
    recorder = VideoRecorder(model, args.output) if args.video else None
    trial = PickupTrial(model, data, recorder)
    summary_path = args.output / "pickup-summary.json"
    try:
        result = trial.run()
        summary_path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "checkpoints"}, indent=2))
    except Exception as error:
        summary_path.write_text(json.dumps({"success": False, "error": str(error)}, indent=2) + "\n")
        raise
    finally:
        with (args.output / "trajectory.jsonl").open("w") as stream:
            for sample in trial.telemetry:
                stream.write(json.dumps(sample) + "\n")
        if recorder is not None:
            recorder.close()


if __name__ == "__main__":
    main()
