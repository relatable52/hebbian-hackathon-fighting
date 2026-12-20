"""Wrist-feedback Astra shallow key insertion, with independent MuJoCo checks."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .key_sim import LOCK_LAYOUTS, mujoco, standalone_scene
from .lock_approach import LockAgent, LockApproach, restore_pickup, run_approach
from .model_pickup import ModelMotion, WristCamera, configured_client, render_recorded_trial, MODEL
from .pickup_key import top_bottom_tool_rotation
from .lock_vision import held_tip_rgb, locate_lock_rgb, update_slot_consensus

# Calibrated 90 mm key geometry: the asymmetric blade centre is about 4 mm
# to one side of the tip. Actual hardware requires measuring this dimension.
BLADE_CENTER_FROM_TIP_M = .0045
INSERTION_DEPTH_M = .008


def insertion_alignment_estimate(position, rotation, tip_tool, slot, slot_axis, fit_quality):
    """Sensor-derived shaft alignment and depth, shared by simulation and RUA."""
    estimated_tip = position + rotation @ tip_tool
    blade_axis_tool = tip_tool / np.linalg.norm(tip_tool)
    width_tool = np.cross([1., 0., 0.], blade_axis_tool)
    width_tool /= np.linalg.norm(width_tool)
    axis, width = rotation @ blade_axis_tool, rotation @ width_tool
    short = np.array([-slot_axis[1], slot_axis[0]])
    shaft_center = estimated_tip[:2] + BLADE_CENTER_FROM_TIP_M*width[:2]
    if axis[2] < -.3:
        shaft_center += axis[:2] * ((slot[2] - estimated_tip[2])/axis[2])
    shaft_delta = shaft_center - slot[:2]
    return {
        "source": "last_visible_wrist_tip_and_measured_kinematics",
        "tip_fit_quality": fit_quality,
        "tip_xyz_estimate_m": estimated_tip.tolist(), "signed_depth_estimate_m": float(slot[2]-estimated_tip[2]),
        "shaft_center_error_xy_m": shaft_delta.tolist(),
        "cross_slot_error_estimate_m": float(shaft_delta @ short),
        "along_slot_error_estimate_m": float(shaft_delta @ slot_axis),
        "blade_down_error_estimate_deg": float(np.degrees(np.arccos(np.clip(-axis[2], -1., 1.)))),
        "blade_cross_tilt_estimate_deg": float(np.degrees(np.arcsin(np.clip(abs(axis[:2]@short), 0., 1.)))),
        "width_alignment_error_estimate_deg": float(np.degrees(np.arccos(np.clip(abs(width[:2]@slot_axis), 0., 1.))))
    }, blade_axis_tool, width_tool

INSERTION_INSTRUCTIONS = """You control a physical-equivalent SO-101 holding the designated key. Use only
fresh wrist RGB, measured joint/tool pose and gripper feedback. Find the red
padlock and its slot. Insert the blade tip shallowly into the slot (target 8 mm,
then verify retention). The task ends without turning or unlocking the lock.
Choose ONE next action per observation. The key must remain pinched. The lock
horizontal location is estimated by wrist imagery; its top plane height is a
surveyed calibration. The measured jaw position relative to its closed command
is retention evidence. If the jaw gap approaches zero or the visible key
shifts, reassess the grasp and abort if it is lost. Tool command versus encoder
pose error can indicate obstruction: withdraw a few mm and realign rather than
forcing the key. No exact object coordinates or contact sensors are provided.

For move specify absolute tool XYZ in metres relative to base_link (+X forward,
+Y left, +Z up), down pitch degrees (0 horizontal, 90 downward), and radial wrist
roll degrees. Wrist roll may be unwrapped between -220 and 60 degrees; use
reachable IK previews and do not rotate above the opening if the tip could
strike the fixture. Each proposal is at most 55 mm translation and 25 degrees
pitch/roll. First obtain a visible slot; then use the visual tip and observed
slot axis. The geometry previews in the observation are approximate target
poses computed from wrist observations, calibrated key dimensions, and encoder
kinematics. Choose a reachable orientation and approach it in safe increments;
the previews do not move the robot. The blade must be aligned with the narrow
slot width and aimed downward. The key's asymmetric blade centre is offset
about 4.5 mm from its tip; a slightly offset tip may centre the blade in the
opening. A tilt along the long axis can fit more easily than tilt across the
narrow dimension. Use the predicted shaft-centre error and the image to refine
alignment. At the opening, move only a few mm at a time and maintain the grip.
The confirmed slot memory averages clear observations of the fixed fixture.
A smaller dark region near the blade can be a partially occluded opening;
use the confirmed slot position rather than chasing that apparent movement.
Once reasonably aligned above the opening, attempt a small descent. If tracking
lags, withdraw and make a small correction toward the confirmed slot centre.
During descent the tip may be occluded; use the latest visually measured grasp
transform and encoder feedback as an approximate depth estimate. Do not assume
that commanded movement implies insertion. If the estimated depth is about
8–12 mm and the measured tool follows the command with the jaw still holding,
request verify. Reassess if uncertain; abort if motion or grasp is unsafe.
An optional calibrated local audio detector reports acoustic transient
candidates with timestamps. Treat a candidate during a near-slot movement
as a reason to pause and inspect the wrist/encoders before choosing another
descent. Audio reports no exact position or verified insertion depth.
Ambient microphone sounds during simulation do not represent virtual contacts.
"""


class LockInsertion(LockApproach):
    allow_key_contact = True
    roll_bounds = (-220., 60.)
    pitch_bounds = (-15., 100.)

    def __init__(self, pickup, camera, top_z):
        super().__init__(pickup, camera, top_z)
        self.tip_tool = None
        self.tip_fit_quality = None
        self.slot_samples = []
        self.confirmed_slot = None
        self.latest_tool_error = 0.
        self.latest_depth = None
        self.trial.phase = "Model: insertion search"

    def remember_slot(self, detection, height):
        """Accumulate clear full-slot observations while the key is above it."""
        update = update_slot_consensus(self.slot_samples, detection, height)
        if update is not None:
            self.confirmed_slot = update
        if self.confirmed_slot is not None:
            self.last_lock = self.confirmed_slot

    def previews(self, slot, slot_axis, tip_tool, blade_axis_tool, width_axis_tool):
        """Pose previews from observed geometry, using only the arm's IK."""
        short = np.array([-slot_axis[1], slot_axis[0]])
        ranked = []
        for pitch in range(68, 91, 4):
            for roll in range(-220, 61, 10):
                # Aim the tip at a short pre-insertion hover, with the blade
                # centre offset toward the middle of the slot. Estimate rather
                # than assume a particular exact key-to-gripper grasp pose.
                goal_tip = np.r_[slot[:2], slot[2] + .012]
                xyz = goal_tip.copy()
                for _ in range(8):
                    rotation = top_bottom_tool_rotation(xyz, self.trial.pan_origin, roll, pitch)
                    width = rotation @ width_axis_tool
                    goal_tip[:2] = slot[:2] - width[:2] * BLADE_CENTER_FROM_TIP_M
                    xyz = goal_tip - rotation @ tip_tool
                if np.any(xyz < [.08, -.16, .065]) or np.any(xyz > [.31, .24, .31]):
                    continue
                axis, width = rotation @ blade_axis_tool, rotation @ width_axis_tool
                down = float(np.degrees(np.arccos(np.clip(-axis[2], -1., 1.))))
                across = float(np.degrees(np.arcsin(np.clip(abs(axis[:2] @ short), 0., 1.))))
                width_error = float(np.degrees(np.arccos(np.clip(abs(width[:2] @ slot_axis), 0., 1.))))
                score = across * 2.5 + width_error + .35*down + .045*abs(roll-self.roll)
                if down <= 38. and across <= 22. and width_error <= 42.:
                    ranked.append((score, xyz, pitch, roll, down, across, width_error, rotation))
        feasible = []
        for _, xyz, pitch, roll, down, across, width_error, rotation in sorted(ranked, key=lambda x: x[0])[:32]:
            try:
                self.trial.solve_tool_ik(xyz, rotation=rotation)
            except RuntimeError:
                continue
            feasible.append({"xyz_m": xyz.tolist(), "pitch_down_deg": pitch, "wrist_roll_deg": roll,
                             "predicted_blade_down_error_deg": round(down, 1),
                             "predicted_cross_slot_tilt_deg": round(across, 1),
                             "predicted_width_alignment_error_deg": round(width_error, 1),
                             "purpose": "12 mm pre-insertion hover; use staged moves to reach"})
            if len(feasible) >= 3:
                break
        return feasible

    def wrist_observation(self, turn):
        state, image = super().wrist_observation(turn)
        self.remember_slot(state["lock_observation"], None if self.latest_depth is None else -self.latest_depth)
        state["previous_visual_lock"] = self.last_lock
        position = np.asarray(state["tool_measured_xyz_m"])
        rotation = np.asarray(state["tool_rotation_from_encoder_kinematics"])
        self.latest_tool_error = float(np.linalg.norm(position - self.xyz))
        tip = state["held_key_tip"]
        if tip.get("quality") == "approximate_visible_tip":
            local = rotation.T @ (np.asarray(tip["tip_xyz_estimate_m"]) - position)
            # Retain a wrist-derived grasp transform during occlusion at the
            # slot. Do not update it from ambiguous near-contact pixels.
            if self.tip_tool is None or self.latest_depth is None or self.latest_depth < -.015:
                direct = tip.get("tip_detection") == "distal_blade_silhouette"
                if self.tip_tool is None or (direct and self.tip_fit_quality != "distal_blade_silhouette"):
                    self.tip_tool = local
                    self.tip_fit_quality = tip.get("tip_detection")
                elif direct and np.linalg.norm(local - self.tip_tool) < .010:
                    self.tip_tool = .65*self.tip_tool + .35*local
        state["tool_position_tracking_error_m"] = self.latest_tool_error
        state["joint_position_tracking_error_rad"] = (
            np.asarray(state["commanded_joints_rad"]) - np.asarray(state["measured_joints_rad"])).tolist()
        self.latest_depth = None
        if self.tip_tool is not None and self.last_lock is not None:
            slot = np.asarray(self.last_lock["slot_xyz_estimate_m"])
            slot_axis = np.asarray(self.last_lock["slot_long_axis_xy_estimate"])
            slot_axis /= np.linalg.norm(slot_axis)
            alignment, blade_axis_tool, width_tool = insertion_alignment_estimate(
                position, rotation, self.tip_tool, slot, slot_axis, self.tip_fit_quality)
            self.latest_depth = alignment["signed_depth_estimate_m"]
            state["insertion_estimate"] = alignment
            # Only offer pose previews while clear of the opening; near the
            # mouth, reason from small visual corrections and tracking error.
            if self.latest_depth < -.020 and self.last_lock["quality"] == "visible_slot_candidate":
                state["estimated_alignment_previews"] = self.previews(slot, slot_axis, self.tip_tool, blade_axis_tool, width_tool)
        return state, image

    def move(self, target):
        goal = np.asarray(target["xyz_m"], dtype=float)
        if self.latest_depth is not None and self.latest_depth > -.009:
            if (np.linalg.norm(goal - self.xyz) > .00601 or abs(target["pitch_down_deg"]-self.pitch) > 5.01
                    or abs(target["wrist_roll_deg"]-self.roll) > 5.01):
                # Retraction is always allowed to clear the mouth.
                if goal[2] <= self.xyz[2] or np.linalg.norm(goal[:2] - self.xyz[:2]) > .003:
                    raise ValueError("At the mouth use <=6 mm translation and <=5 degree orientation changes, or retract upward")
        if self.latest_tool_error > .004 and goal[2] < self.xyz[2]:
            raise ValueError("Encoder tracking error increased; retract and reassess instead of pressing down")
        outcome = super().move(target)
        actual = self.data.site(self.trial.tool_id).xpos
        error = float(np.linalg.norm(actual - goal))
        if error > .004:
            return {"status": "tracking_lag", "tool_position_error_m": error}
        return outcome

    def execute(self, decision):
        if decision["action"] != "verify":
            return super().execute(decision)
        if self.last_lock is None or self.latest_depth is None:
            return {"status": "refused", "reason": "Confirm the observed opening and tracked tip first"}
        if self.data.joint("arm_gripper").qpos[0] - self.data.ctrl[self.trial.gripper] < .01:
            return {"status": "refused", "reason": "Jaw gap suggests the key is no longer held"}
        self.trial.phase = "Hold lifted key"
        self.trial.hold_steps = self.trial.opposed_face_steps = 0
        try:
            self.trial.wait(2.)
        except RuntimeError as error:
            return {"status": "stopped", "reason": str(error)}
        metrics = self.evaluation()
        frame = self.data.site("lock_keyway_entry")
        local = frame.xmat.reshape(3, 3).T @ (np.asarray(metrics["tip_xyz_m"]) - frame.xpos)
        depth = float(-local[2])
        fraction = self.trial.opposed_face_steps / max(1, self.trial.hold_steps)
        inside = abs(local[0]) <= .011 and abs(local[1]) <= .003
        passed = (.005 <= depth <= .018 and inside and metrics["blade_down_angle_deg"] <= 27.
                  and fraction >= .95 and metrics["opposing_face_contacts"] and not metrics["arm_fixture_contacts"])
        return {"status": "verified" if passed else "verification_failed", "insertion_depth_m": depth,
                "tip_inside_slot_bounds": bool(inside), "tip_slot_local_xyz_m": local.tolist(),
                "hold_seconds": 2., "opposing_face_contact_fraction": fraction, **metrics}


def restore_approach(pickup, directory, *, resume_insertion=False):
    summary = json.loads((directory / "lock-summary.json").read_text())
    valid_stage = summary.get("success") or (resume_insertion and summary.get("task") == "shallow_insertion")
    if not valid_stage or summary.get("decision_source") != "live_api":
        raise ValueError("Provide a verified live lock-approach directory")
    sample = json.loads((directory / "trajectory.jsonl").read_text().splitlines()[-1])
    moves = [json.loads(line) for line in (directory / "lock-decisions.jsonl").open()]
    target = next(x["decision"]["target"] for x in reversed(moves) if x["decision"]["action"] == "move" and x["execution"]["status"] == "executed")
    d = pickup.data
    d.qpos[pickup.trial.qadr] = sample["joint_positions_radians"][:5]
    d.joint("arm_gripper").qpos[0] = sample["joint_positions_radians"][5]
    d.joint("key_free").qpos[:] = sample["key_position_m"] + sample["key_quaternion_wxyz"]
    d.ctrl[:] = sample["joint_targets_radians"]
    d.qvel[:] = 0.
    d.time = 0.
    pickup.commanded_pose = np.asarray(target["xyz_m"])
    pickup.trial.wrist_roll_deg = target["wrist_roll_deg"]
    pickup.gripper_closed, pickup.gripper_open = True, False
    pickup.trial.closing_started = True
    pickup.trial.telemetry.clear()
    pickup.trial.steps = 0
    mujoco.mj_forward(pickup.model, d)
    return target


def restore_visual_memory(motion, directory):
    """Reprocess only the preceding wrist frames and robot measurements."""
    previous_tip = None
    previous_slot = None
    for record in map(json.loads, (directory / "lock-decisions.jsonl").open()):
        state = record["model_observation"]["state"]
        image = np.asarray(Image.open(directory / f"turn_{record['turn']:03d}_wrist.png").convert("RGB"))
        meta = state["wrist_camera"]
        position = np.asarray(state["tool_measured_xyz_m"])
        rotation = np.asarray(state["tool_rotation_from_encoder_kinematics"])
        visual_memory = state.get("previous_visual_lock")
        if visual_memory and visual_memory.get("source") == "consensus_of_clear_wrist_slot_observations":
            previous_slot = visual_memory
        alignment = state.get("insertion_estimate")
        if alignment and alignment.get("tip_fit_quality") == "distal_blade_silhouette":
            previous_tip = rotation.T @ (np.asarray(alignment["tip_xyz_estimate_m"]) - position)
        tip = held_tip_rgb(image, position, rotation,
                           np.asarray(meta["camera_position_from_forward_kinematics_m"]),
                           np.asarray(meta["camera_rotation_from_forward_kinematics"]), meta["vertical_fov_deg"])
        lock = locate_lock_rgb(image, np.asarray(meta["camera_position_from_forward_kinematics_m"]),
                               np.asarray(meta["camera_rotation_from_forward_kinematics"]),
                               meta["vertical_fov_deg"], motion.top_z, (.035, .36, .040, .28))
        tip_xyz = tip.get("tip_xyz_estimate_m")
        motion.remember_slot(lock, None if tip_xyz is None else tip_xyz[2]-motion.top_z)
        if tip.get("tip_detection") != "distal_blade_silhouette" or tip.get("quality") != "approximate_visible_tip":
            continue
        measured = np.asarray(tip["tip_xyz_estimate_m"])
        if measured[2] < motion.top_z + .015:
            continue  # a near-slot silhouette may include the fixture
        local = rotation.T @ (measured - position)
        if motion.tip_tool is None:
            motion.tip_tool, motion.tip_fit_quality = local, "distal_blade_silhouette"
        elif np.linalg.norm(local - motion.tip_tool) < .010:
            motion.tip_tool = .65*motion.tip_tool + .35*local
    if motion.confirmed_slot is None and previous_slot is not None:
        motion.confirmed_slot = motion.last_lock = previous_slot
    if motion.tip_tool is None and previous_tip is not None:
        motion.tip_tool, motion.tip_fit_quality = previous_tip, "distal_blade_silhouette"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--from-approach", type=Path)
    start.add_argument("--from-pickup", type=Path)
    start.add_argument("--resume-insertion", type=Path, help="Continue the measured state of an earlier live insertion attempt")
    parser.add_argument("--layout", choices=LOCK_LAYOUTS, default="lowered")
    parser.add_argument("--render-replay", type=Path)
    parser.add_argument("--max-actions", type=int, default=35)
    parser.add_argument("--timeout", type=float, default=30.)
    parser.add_argument("--audio-noise-profile", type=Path, help="Optional calibrated actual microphone noise profile")
    parser.add_argument("--microphone-device", type=int)
    args = parser.parse_args()
    if args.render_replay:
        summary = json.loads((args.render_replay / "lock-summary.json").read_text())
        render_recorded_trial(args.render_replay, lock_layout=summary["layout"], decisions_file="lock-decisions.jsonl")
        return
    if args.output is None or not (args.from_pickup or args.from_approach or args.resume_insertion):
        parser.error("Provide --output and a live pickup, approach or insertion checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    client = configured_client(args.timeout)
    print("Model access verified:", client.verify_model(), flush=True)
    if args.from_approach or args.resume_insertion:
        args.layout = json.loads(((args.from_approach or args.resume_insertion) / "lock-summary.json").read_text())["layout"]
    model, data = standalone_scene(lock_layout=args.layout)
    pickup = ModelMotion(model, data)
    camera = WristCamera(model)
    try:
        if args.from_approach or args.resume_insertion:
            target = restore_approach(pickup, args.from_approach or args.resume_insertion,
                                      resume_insertion=bool(args.resume_insertion))
        else:
            restore_pickup(pickup, args.from_pickup)
            target = {"pitch_down_deg": 55., "wrist_roll_deg": pickup.trial.wrist_roll_deg}
        motion = LockInsertion(pickup, camera, LOCK_LAYOUTS[args.layout]["top_m"])
        motion.pitch, motion.roll = target["pitch_down_deg"], target["wrist_roll_deg"]
        if args.resume_insertion:
            restore_visual_memory(motion, args.resume_insertion)
        with ExitStack() as resources:
            monitor = None
            if args.audio_noise_profile:
                from contact_audio import continuous_contact_audio
                monitor = resources.enter_context(continuous_contact_audio(
                    args.output / "audio", args.audio_noise_profile, device=args.microphone_device))
            result = run_approach(LockAgent(client, INSERTION_INSTRUCTIONS), motion, args.output,
                                  args.max_actions, audio_monitor=monitor)
        result.update(model=MODEL, layout=args.layout, decision_source="live_api", task="shallow_insertion")
        (args.output / "lock-summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(json.dumps(result, indent=2), flush=True)
    finally:
        camera.close()
        with (args.output / "trajectory.jsonl").open("w") as stream:
            for row in pickup.trial.telemetry:
                stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
