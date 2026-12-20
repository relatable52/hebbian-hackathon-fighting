"""Run Astra's wrist-camera key pickup on a calibrated RUA SO-101.

The default is a read-only observation and model proposal. Pass --execute to
run individually previewed model actions on a physically calibrated arm.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack
import io
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

import numpy as np
from PIL import Image
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    ArmMode, JobGripper, JobJointsGoal, JobMove, JobWaypoint,
    PosePreviewCandidate, PreviewPose, ProjectedPoseOutcome, QuaternionOrientation,
)
from hebbian_rua.client.environment import load_environment

from simulator.model_pickup import (
    Action, AstraMovementAgent, configured_client, grasp_alignment_feedback, mujoco,
    EDGE_PRESSURE_RAMP,
)
from simulator.pickup_key import top_bottom_tool_rotation
from simulator.wrist_observation import locate_key_rgb, KEY_THICKNESS_M
from simulator.lock_approach import LockAgent
from simulator.lock_vision import locate_lock_rgb, held_tip_rgb, update_slot_consensus
from simulator.lock_insertion import INSERTION_INSTRUCTIONS, insertion_alignment_estimate

# Use the team's existing RUA connection, coordinate and job helpers.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "amit_kumar/Hebbian_Hackathon"))
from cartesian_hw import (access_token, base_frame, check_arm_joints, check_state,
                          execute_move, relative_pose, rotate_orientation, rotate_z,
                          wait_for_holding, SETTLE_NS)


def calibration_array(calibration, field, shape):
    values = np.asarray(calibration[field], dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid calibration field: {field}")
    return values


def load_calibration(path):
    config = json.loads(path.read_text())
    for field, shape in (("platform_bounds_xy_m", (4,)), ("shoulder_pan_origin_m", (3,)),
                         ("approach_xy_m", (2,)), ("closing_xy_m", (2,)),
                         ("camera_position_in_tool_m", (3,)), ("camera_rotation_in_tool", (3, 3))):
        calibration_array(config, field, shape)
    rotation = np.asarray(config["camera_rotation_in_tool"])
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=.002) or np.linalg.det(rotation) < .998:
        raise ValueError("Camera rotation must be a proper orthonormal matrix")
    for field in ("platform_top_m", "camera_vertical_fov_deg", "wrist_roll_deg",
                  "gripper_closed_rad", "gripper_open_rad", "pickup_opening"):
        if not np.isfinite(config[field]):
            raise ValueError(f"Invalid calibration field: {field}")
    x0, x1, y0, y1 = config["platform_bounds_xy_m"]
    if not x0 < x1 or not y0 < y1 or not 0 < config["camera_vertical_fov_deg"] < 180:
        raise ValueError("Invalid calibrated platform or camera dimensions")
    if (not 0 < config["pickup_opening"] <= 1
            or config["gripper_open_rad"] <= config["gripper_closed_rad"]):
        raise ValueError("Invalid calibrated gripper endpoints")
    if not config["camera_name"] or len(config["camera_size_px"]) != 2:
        raise ValueError("Provide the wrist camera name and calibrated image dimensions")
    return config


def rotation_from_xyzw(quaternion):
    x, y, z, w = quaternion
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, np.asarray([w, x, y, z], dtype=float))
    return rotation.reshape(3, 3)


def rotation_to_xyzw(rotation):
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation).ravel())
    return [*quaternion[1:].tolist(), float(quaternion[0])]


class HardwarePickup:
    def __init__(self, client, arm, config, speed):
        self.client, self.arm, self.config, self.speed = client, arm, config, speed
        self.last_target = None
        self.open_commanded = self.close_commanded = False
        self.jaw_command = None
        self.last_camera_stamp = None
        self.top = config["platform_top_m"]
        self.edge = config["platform_bounds_xy_m"][0]

    @property
    def closed_angle(self):
        return self.config["gripper_closed_rad"]

    def jaw_angle(self, opening):
        return self.closed_angle + opening * (self.config["gripper_open_rad"] - self.closed_angle)

    def prompt_context(self):
        c = self.config
        return json.dumps({
            "platform_bounds_xy_m": c["platform_bounds_xy_m"], "platform_top_m": self.top,
            "nominal_approach_xy_m": c["approach_xy_m"], "nominal_closing_xy_m": c["closing_xy_m"],
            "hover_height_m": self.top + .030, "press_height_m": self.top,
            "pressure_easing_height_m": self.top + .0028,
            "verification_minimum_tool_height_m": self.top + .070,
            "preferred_final_tool_height_m": self.top + .090,
            "wrist_roll_deg": c["wrist_roll_deg"], "empty_closed_jaw_rad": self.closed_angle,
            "goal": "Approach normal to the wide outer edge of the handle, with 90 +/- 5 degrees alignment. Slide with the upper finger, avoid sideways shear, ease pressure at the edge, close underneath, and lift only when the image and encoder support a grip. Use one observation-dependent action at a time. Nominal coordinates are a calibration reference; use the physical wrist image to decide motion.",
        })

    async def observe(self):
        robot = await self.client.state()
        state = next(item for item in robot.arms if item.arm == self.arm.name)
        check_state(state)
        check_arm_joints(robot.joint_names, state)
        if state.gripper_opening is None:
            raise RuntimeError("RUA has no measured gripper opening")
        frame = await self.client.camera_jpeg(self.config["camera_name"])
        stamp = frame.captured_at_unix_ns
        if stamp is not None and (time.time_ns() - stamp > 2_000_000_000
                                  or self.last_camera_stamp is not None and stamp <= self.last_camera_stamp):
            raise RuntimeError("No fresh wrist camera frame; reassess the camera connection")
        self.last_camera_stamp = stamp
        rgb = np.asarray(Image.open(io.BytesIO(frame.jpeg)).convert("RGB"))
        if [rgb.shape[1], rgb.shape[0]] != self.config["camera_size_px"]:
            raise RuntimeError("Wrist image dimensions differ from the calibration")
        position, quat = relative_pose(state, state.tool)
        tool_rotation = rotation_from_xyzw(quat)
        camera_position = np.asarray(position) + tool_rotation @ np.asarray(self.config["camera_position_in_tool_m"])
        camera_rotation = tool_rotation @ np.asarray(self.config["camera_rotation_in_tool"])
        key_estimate = (locate_key_rgb(rgb, camera_position, camera_rotation,
                                       self.config["camera_vertical_fov_deg"], self.top + KEY_THICKNESS_M,
                                       self.config["platform_bounds_xy_m"])
                        if not self.close_commanded else {"quality": "disabled_after_gripper_closure"})
        camera_metadata = {
            "camera_id": self.config["camera_name"], "size_px": self.config["camera_size_px"],
            "camera_position_from_forward_kinematics_m": camera_position.tolist(),
            "camera_rotation_from_forward_kinematics": camera_rotation.tolist(),
            "vertical_fov_deg": self.config["camera_vertical_fov_deg"], "key_estimate": key_estimate,
        }
        forward = tool_rotation[:, 2]
        measured_jaw = self.jaw_angle(state.gripper_opening)
        observation = {
            "tool_measured_xyz_m": position,
            "tool_last_commanded_xyz_m": None if self.last_target is None else self.last_target.tolist(),
            "tool_forward_axis": forward.tolist(), "calibrated_wrist_roll_deg": self.config["wrist_roll_deg"],
            "tool_rotation_from_encoder_kinematics": tool_rotation.tolist(),
            "grasp_alignment": grasp_alignment_feedback(forward, camera_metadata),
            "joint_names": robot.joint_names, "measured_joints_rad": state.measured_joints,
            "measured_joint_velocities_rad_s": state.measured_joint_velocities,
            "commanded_joints_rad": state.commanded_joints,
            "workspace_calibration": {"platform_bounds_xy_m": self.config["platform_bounds_xy_m"],
                                      "platform_top_m": self.top, "pickup_edge_x_m": self.edge},
            "gripper_measured_rad": measured_jaw, "gripper_measured_opening": state.gripper_opening,
            "gripper_commanded_rad": self.jaw_command, "gripper_empty_closed_rad": self.closed_angle,
            "gripper_position_error_rad": None if self.jaw_command is None else measured_jaw - self.jaw_command,
            "gripper_open_commanded": self.open_commanded, "gripper_close_commanded": self.close_commanded,
            "wrist_camera": camera_metadata,
        }
        return state, observation, frame.jpeg

    async def preview_move(self, state, target):
        if target is None or target.rpy_deg is not None:
            raise ValueError("Use base-link XYZ and the calibrated wrist orientation")
        goal = np.asarray(target.xyz_m)
        y = self.config["approach_xy_m"][1]
        lower = np.array([self.edge - .015, y - .030, self.top - .003])
        upper = np.array([self.config["approach_xy_m"][0] + .025, y + .030, self.top + .105])
        if np.any(goal < lower) or np.any(goal > upper):
            raise ValueError("Target exceeds the calibrated pickup workspace")
        if self.last_target is None:
            if not self.open_commanded or goal[2] < self.top + .020:
                raise ValueError("Open the gripper and approach at a clear hover height")
            points = [goal]
        else:
            delta = goal - self.last_target
            near = min(goal[2], self.last_target[2]) < self.top + .010
            if not self.close_commanded and near and (np.linalg.norm(delta[:2]) > .016 or delta[2] < -.012):
                raise ValueError("Limit near-surface moves to 16 mm horizontally and 12 mm downward")
            sliding = not self.close_commanded and near and delta[0] < -.001
            max_step = .002 if sliding else .012
            count = max(1, int(np.ceil(np.linalg.norm(delta) / max_step)))
            points = [self.last_target + delta * i / count for i in range(1, count + 1)]
            if sliding:
                for point in points:
                    point[2] = max(point[2], self.top + EDGE_PRESSURE_RAMP * max(0., self.edge + .004 - point[0]))
        angles = [(55., self.config["wrist_roll_deg"])] * len(points)
        duration = max(.4 * len(points), 2.5 if self.last_target is None else .4)
        return await self.preview_tool_points(state, points, angles, duration), points[-1]

    async def preview_tool_points(self, state, points, angles, duration):
        """Preview the pose samples of one model-selected movement in RUA."""
        base, base_yaw = base_frame(state)
        candidates = []
        for point, (pitch, roll) in zip(points, angles, strict=True):
            rotation = top_bottom_tool_rotation(point, self.config["shoulder_pan_origin_m"], roll, pitch)
            world = np.asarray(base) + rotate_z(point, base_yaw)
            quat = rotate_orientation(rotation_to_xyzw(rotation), base_yaw)
            candidates.append(PosePreviewCandidate(id=str(uuid4()), pose=PreviewPose(
                position=world.tolist(), orientation=QuaternionOrientation(quaternion=quat), max_joint_speed=self.speed,
            )))
        preview = await self.arm.preview_poses(candidates)
        goals = []
        for candidate, reply in zip(candidates, preview.results, strict=True):
            if candidate.id != reply.id:
                raise RuntimeError("Unexpected RUA preview identifier")
            projection = getattr(reply.answer, "projection", None)
            outcome = projection.outcome if projection is not None else None
            if not isinstance(outcome, ProjectedPoseOutcome) or not outcome.within_tolerance:
                raise ValueError("RUA could not preview the calibrated tool pose")
            goals.append(JobJointsGoal(joints=outcome.pose.joints))
        move = JobMove(goal=goals[-1], at_seconds=duration, max_joint_speed=self.speed,
                       waypoints=[JobWaypoint(at=goal, at_seconds=duration * i / len(goals))
                                  for i, goal in enumerate(goals[:-1], 1)])
        return move

    async def execute(self, decision, observed_state):
        if decision.action in (Action.MOVE, Action.OPEN_GRIPPER, Action.CLOSE_GRIPPER) and decision.confidence == "low":
            return {"status": "refused", "reason": "Low-confidence action"}
        state = await self.arm.state()
        check_state(state)
        if state.mode != ArmMode.holding or state.revision != observed_state.revision:
            raise RuntimeError("Arm state changed since observation; stop and reassess")
        if np.linalg.norm(np.asarray(state.tool.position) - observed_state.tool.position) > .003:
            raise RuntimeError("Arm moved since observation; stop and reassess")
        try:
            if decision.action is Action.MOVE:
                command, endpoint = await self.preview_move(state, decision.target)
                finished = await execute_move(self.arm, state, command, purpose="Astra key pickup: move")
                await wait_for_holding(self.client, self.arm.name, finished + SETTLE_NS)
                self.last_target = endpoint
            elif decision.action in (Action.OPEN_GRIPPER, Action.CLOSE_GRIPPER):
                if decision.action is Action.CLOSE_GRIPPER:
                    if not self.open_commanded or self.last_target is None or self.last_target[2] < self.top + .0024:
                        raise ValueError("Ease upper pressure over the exposed bow before closing")
                    opening = 0.
                else:
                    opening = self.config["pickup_opening"]
                command = JobGripper(gripper_opening=opening, max_joint_speed=self.speed)
                finished = await execute_move(self.arm, state, command, purpose=f"Astra key pickup: {decision.action.value}")
                await wait_for_holding(self.client, self.arm.name, finished + SETTLE_NS)
                self.jaw_command = self.jaw_angle(opening)
                self.open_commanded, self.close_commanded = opening > 0., opening == 0.
            elif decision.action is Action.VERIFY:
                if (not self.close_commanded or self.last_target is None or self.last_target[2] < self.top + .070
                        or state.gripper_opening is None or self.jaw_angle(state.gripper_opening) - self.closed_angle < .01):
                    raise ValueError("Lift clear and confirm a nonempty encoder gap before verification")
                await asyncio.sleep(2.)
                _, final, jpeg = await self.observe()
                self.final_image = jpeg
                self.final_observation = final
                gap = final["gripper_position_error_rad"]
                return {"status": "operator_verification_required" if gap is not None and gap >= .01 else "verification_failed_encoder",
                        "hold_seconds": 2., "final_gripper_position_error_rad": gap}
            elif decision.action is Action.REASSESS:
                return {"status": "observed"}
            elif decision.action is Action.ABORT:
                return {"status": "aborted", "reason": decision.rationale}
            else:
                raise ValueError("Action not supported by the pickup loop")
            return {"status": "executed"}
        except ValueError as error:
            return {"status": "refused", "reason": str(error)}


async def execute_acoustic_guarded_move(motion, state, command, detector):
    """Cancel an active RUA move on a new, calibrated acoustic transient."""
    started = time.monotonic_ns()
    task = asyncio.create_task(execute_move(motion.arm, state, command, purpose="Astra key: lock approach"))
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=.01)
            event = detector.event_after(started)
            if event is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                held = await asyncio.wait_for(wait_for_holding(motion.client, motion.arm.name), timeout=5.)
                position, _ = relative_pose(held, held.tool)
                motion.last_target = np.asarray(position)
                return None, event
        return await task, None
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


async def approach_lock(motion, astra, args, audio_monitor=None):
    """After the model's pickup hold request, use only live physical feedback."""
    config = motion.config
    top = float(config["lock_top_plane_m"])
    bounds = calibration_array(config, "lock_search_bounds_xy_m", (4,))
    tip_offset = calibration_array(config, "held_tip_offset_tool_m", (3,))
    limits = calibration_array(config, "lock_motion_bounds_m", (2, 3))
    pitch, roll = 55., config["wrist_roll_deg"]
    insertion = args.insert_key
    agent = LockAgent(astra, INSERTION_INSTRUCTIONS) if insertion else LockAgent(astra)
    history = []
    last_lock = None
    slot_samples = []
    confirmed_slot = None
    visible_tip_tool = None
    tip_fit_quality = None
    depth_estimate = None
    audio_since = time.monotonic_ns()
    output = args.output / "lock"
    output.mkdir()
    for turn in range(1, args.max_actions + 1):
        state, feedback, image = await motion.observe()
        rgb = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"))
        meta = feedback["wrist_camera"]
        camera_position = np.asarray(meta["camera_position_from_forward_kinematics_m"])
        camera_rotation = np.asarray(meta["camera_rotation_from_forward_kinematics"])
        detection = locate_lock_rgb(rgb, camera_position, camera_rotation, meta["vertical_fov_deg"], top, bounds)
        if ("slot_xyz_estimate_m" in detection and (detection["quality"] == "visible_slot_candidate"
                or last_lock is None or last_lock["quality"] != "visible_slot_candidate")):
            last_lock = {**detection, "observed_turn": turn}
        if insertion:
            update = update_slot_consensus(slot_samples, detection, None if depth_estimate is None else -depth_estimate)
            if update is not None:
                confirmed_slot = update
            if confirmed_slot is not None:
                last_lock = confirmed_slot
        tip = held_tip_rgb(rgb, np.asarray(feedback["tool_measured_xyz_m"]),
                           np.asarray(feedback["tool_rotation_from_encoder_kinematics"]),
                           camera_position, camera_rotation, meta["vertical_fov_deg"], tip_offset)
        feedback.update(lock_observation=detection, previous_visual_lock=last_lock,
                        held_key_tip=tip, lock_top_plane_z_m=top,
                        commanded_tool_xyz_m=motion.last_target.tolist(),
                        commanded_pitch_down_deg=pitch, commanded_wrist_roll_deg=roll,
                        workspace_bounds_m=limits.tolist())
        if insertion:
            tool_position = np.asarray(feedback["tool_measured_xyz_m"])
            tool_rotation = np.asarray(feedback["tool_rotation_from_encoder_kinematics"])
            feedback["tool_position_tracking_error_m"] = float(np.linalg.norm(tool_position-motion.last_target))
            if tip.get("quality") == "approximate_visible_tip" and (depth_estimate is None or depth_estimate < -.015):
                observed_tip = tool_rotation.T @ (np.asarray(tip["tip_xyz_estimate_m"]) - tool_position)
                direct = tip.get("tip_detection") == "distal_blade_silhouette"
                if visible_tip_tool is None or (direct and tip_fit_quality != "distal_blade_silhouette"):
                    visible_tip_tool, tip_fit_quality = observed_tip, tip.get("tip_detection")
                elif direct and np.linalg.norm(observed_tip-visible_tip_tool) < .010:
                    visible_tip_tool = .65*visible_tip_tool+.35*observed_tip
            if visible_tip_tool is not None and last_lock is not None:
                axis = np.asarray(last_lock["slot_long_axis_xy_estimate"])
                alignment, _, _ = insertion_alignment_estimate(tool_position, tool_rotation, visible_tip_tool,
                    np.asarray(last_lock["slot_xyz_estimate_m"]), axis/np.linalg.norm(axis), tip_fit_quality)
                feedback["insertion_estimate"] = alignment
                depth_estimate = alignment["signed_depth_estimate_m"]
        observation = {"turn": turn, "state": feedback, "camera_views": ["wrist"], "previous_actions": history[-3:],
                       "audio_feedback": audio_monitor.snapshot(audio_since) if audio_monitor else {"status": "unavailable"}}
        (output / f"turn_{turn:03d}_wrist.jpg").write_bytes(image)
        decision = await asyncio.to_thread(agent.decide, observation, image)
        audio_since = time.monotonic_ns()
        action = decision["action"]
        outcome = {"status": "observed"}
        if action == "move":
            target = decision["target"]
            goal = np.asarray(target["xyz_m"], dtype=float)
            next_pitch, next_roll = target["pitch_down_deg"], target["wrist_roll_deg"]
            delta = goal - motion.last_target
            pitch_max, roll_min = (100., -220.) if insertion else (90., -140.)
            if (decision["confidence"] == "low" or goal.shape != (3,) or not np.isfinite(np.r_[goal, next_pitch, next_roll]).all()
                    or np.any(goal < limits[0]) or np.any(goal > limits[1]) or np.linalg.norm(delta) > .05501
                    or abs(next_pitch - pitch) > 25.01 or abs(next_roll - roll) > 25.01
                    or not -15 <= next_pitch <= pitch_max or not roll_min <= next_roll <= 60):
                outcome = {"status": "refused", "reason": "Use a small, confident target inside the calibrated lock workspace"}
            elif feedback["gripper_position_error_rad"] < .01:
                outcome = {"status": "refused", "reason": "Measured jaw gap suggests the key may have slipped"}
            elif insertion and depth_estimate is not None and depth_estimate > -.009 and delta[2] <= 0 and (
                    np.linalg.norm(delta) > .00601 or abs(next_pitch-pitch) > 5.01 or abs(next_roll-roll) > 5.01):
                outcome = {"status": "refused", "reason": "At the slot mouth, use small corrections or withdraw upward"}
            elif insertion and feedback["tool_position_tracking_error_m"] > .004 and delta[2] < 0:
                outcome = {"status": "refused", "reason": "Encoder tracking lag; withdraw and reassess"}
            else:
                count = max(1, int(np.ceil(max(np.linalg.norm(delta)/.012, abs(next_pitch-pitch)/8, abs(next_roll-roll)/8))))
                points = [motion.last_target + delta*i/count for i in range(1, count+1)]
                angles = [(pitch+(next_pitch-pitch)*i/count, roll+(next_roll-roll)*i/count) for i in range(1, count+1)]
                latest = await motion.arm.state()
                check_state(latest)
                if (latest.mode != ArmMode.holding or latest.revision != state.revision
                        or np.linalg.norm(np.asarray(latest.tool.position) - state.tool.position) > .003):
                    raise RuntimeError("Arm state changed during reasoning; stop and reassess")
                try:
                    command = await motion.preview_tool_points(latest, points, angles, .50*count)
                    # Acoustic events interrupt only a fine downward action
                    # near the observed lock, without a simultaneous wrist turn.
                    tip_xyz = tip.get("tip_xyz_estimate_m")
                    near_slot = (insertion and depth_estimate is not None and depth_estimate >= -.05
                                 or tip_xyz is not None and 0. <= tip_xyz[2] - top <= .05)
                    armed = (audio_monitor is not None and last_lock is not None
                             and near_slot and goal[2] < motion.last_target[2]
                             and abs(next_pitch-pitch) < .01 and abs(next_roll-roll) < .01)
                    if armed:
                        finished, event = await execute_acoustic_guarded_move(motion, latest, command, audio_monitor)
                    else:
                        finished = await execute_move(motion.arm, latest, command, purpose="Astra key: lock approach")
                        event = None
                    if event is not None:
                        outcome = {"status": "acoustic_reassessment_required", "event": event}
                    else:
                        await wait_for_holding(motion.client, motion.arm.name, finished + SETTLE_NS)
                        motion.last_target, pitch, roll = goal, next_pitch, next_roll
                        outcome = {"status": "executed"}
                except ValueError as error:
                    outcome = {"status": "refused", "reason": str(error)}
        elif action == "verify":
            if insertion and (last_lock is None or depth_estimate is None or depth_estimate < .005):
                outcome = {"status": "refused", "reason": "Confirm an observed opening and estimated shallow insertion depth"}
            elif not insertion and (detection["quality"] != "visible_slot_candidate" or tip["quality"] != "approximate_visible_tip"):
                outcome = {"status": "refused", "reason": "Confirm the slot candidate and key tip in a fresh wrist image first"}
            else:
                await asyncio.sleep(2.)
                _, final, final_image = await motion.observe()
                (output / "wrist_final.jpg").write_bytes(final_image)
                gap = final["gripper_position_error_rad"]
                outcome = {"status": "operator_verification_required" if gap is not None and gap >= .01 else "verification_failed_encoder",
                           "hold_seconds": 2., "final_gripper_position_error_rad": gap,
                           "estimated_insertion_depth_m": depth_estimate if insertion else None}
        elif action == "abort":
            outcome = {"status": "aborted"}
        record = {"turn": turn, "model_observation": observation, "decision": decision, "execution": outcome}
        with (output / "lock-decisions.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        history.append({"decision": decision, "execution": outcome})
        print(f"Lock turn {turn}: {action} | {outcome['status']}", flush=True)
        if outcome["status"] in {"operator_verification_required", "verification_failed_encoder", "aborted"}:
            break


async def run(args):
    config = load_calibration(args.calibration)
    if args.insert_key and not args.approach_lock:
        raise SystemExit("--insert-key requires --approach-lock and a calibrated lock fixture")
    if args.approach_lock:
        calibration_array(config, "lock_search_bounds_xy_m", (4,))
        calibration_array(config, "held_tip_offset_tool_m", (3,))
        calibration_array(config, "lock_motion_bounds_m", (2, 3))
        if not np.isfinite(config["lock_top_plane_m"]):
            raise ValueError("Survey the physical lock-top plane before enabling lock approach")
    if args.execute and config.get("hardware_calibrated") is not True:
        raise SystemExit("Complete the actual robot, camera, gripper and platform calibration before --execute")
    if not 0 < args.speed <= .25 or args.max_actions < 1:
        raise SystemExit("Use a positive action budget and a speed of 0.25 rad/s or below")
    load_environment(Path(__file__).resolve().parent / ".env")
    api_url = args.api_url or os.getenv("RUA_API_URL") or "http://127.0.0.1:8792"
    astra = configured_client(args.timeout)
    astra.verify_model()
    args.output.mkdir(parents=True, exist_ok=False)
    async with AsyncExitStack() as resources:
        if os.getenv("RUA_USE_CLI_AUTH") == "1" and not os.getenv("RUA_API_TOKEN"):
            from audio_sync import auth_token
            token = auth_token(api_url)
        else:
            token = access_token(api_url)
        client = await resources.enter_async_context(RuaClient(api_url, robot=args.robot, bearer_token=token))
        name = await client.resolve_arm_name(args.arm or os.getenv("RUA_ARM"))
        arm = client.arm(name, required_cameras=(config["camera_name"],))
        if args.execute:
            if (await arm.state()).mode != ArmMode.holding:
                raise RuntimeError("Enable the assigned arm and confirm holding before executing")
            caps = await client.get_server_capabilities()
            await resources.enter_async_context(client.session(record=args.record or caps.recording_required))
        monitor = None
        if args.audio_noise_profile and args.approach_lock:
            from audio_sync import RuaReader
            from contact_audio import continuous_contact_audio
            reader = RuaReader(api_url, token)
            robot = await asyncio.to_thread(reader.select, args.robot or os.getenv("RUA_ROBOT"))
            monitor = resources.enter_context(continuous_contact_audio(
                args.output / "audio", args.audio_noise_profile, device=args.microphone_device,
                reader=reader, robot=robot, arm=name))
        motion = HardwarePickup(client, arm, config, args.speed)
        agent = AstraMovementAgent(astra, hardware_context=motion.prompt_context())
        history = []
        for turn in range(1, (args.max_actions if args.execute else 1) + 1):
            state, feedback, image = await motion.observe()
            observation = {"turn": turn, "state": feedback, "previous_actions": history[-3:],
                           "camera_views": ["wrist"], "audio_source": "none"}
            (args.output / f"turn_{turn:03d}_wrist.jpg").write_bytes(image)
            decision = await asyncio.to_thread(agent.decide, observation, [image])
            proposal = {"action": decision.action.value, "rationale": decision.rationale,
                        "confidence": decision.confidence,
                        "target": None if decision.target is None else {"frame": decision.target.frame,
                                   "xyz_m": decision.target.xyz_m, "rpy_deg": decision.target.rpy_deg}}
            result = await motion.execute(decision, state) if args.execute else {"status": "proposal_only"}
            record = {"turn": turn, "model_observation": observation, "decision": proposal, "execution": result}
            with (args.output / "model-decisions.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            history.append({"decision": proposal, "execution": result})
            print(f"Turn {turn}: {decision.action.value} | {result['status']} | {decision.rationale}", flush=True)
            if result["status"] in ("operator_verification_required", "verification_failed_encoder"):
                (args.output / "wrist_final.jpg").write_bytes(motion.final_image)
                (args.output / "verification.json").write_text(json.dumps({"result": result,
                                                                            "observation": motion.final_observation}, indent=2))
                if result["status"] == "operator_verification_required" and args.approach_lock:
                    await approach_lock(motion, astra, args, audio_monitor=monitor)
                break
            if result["status"] in ("aborted", "proposal_only"):
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--api-url")
    parser.add_argument("--robot")
    parser.add_argument("--arm")
    parser.add_argument("--execute", action="store_true", help="Move the enabled, calibrated physical arm")
    parser.add_argument("--approach-lock", action="store_true", help="Continue reasoning toward the observed lock after pickup")
    parser.add_argument("--insert-key", action="store_true", help="Experimental shallow slot insertion after visual lock detection")
    parser.add_argument("--audio-noise-profile", type=Path, help="Optional local calibrated acoustic event monitor during lock approach")
    parser.add_argument("--microphone-device", type=int)
    parser.add_argument("--record", action="store_true", help="Record the RUA session")
    parser.add_argument("--speed", type=float, default=.15)
    parser.add_argument("--max-actions", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=60.)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
