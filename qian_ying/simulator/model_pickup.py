"""Astra observes and controls the simulated top/bottom gripper one action at a time."""
from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack
import getpass
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .key_sim import camera_snapshot, key_state, mujoco, standalone_scene
    from .pickup_key import ARM_JOINTS, PickupTrial, THIN_KEY_CLOSED_RAD
    from .wrist_observation import WristCamera, PLATFORM_BOUNDS_M, PLATFORM_TOP_M
else:
    from key_sim import camera_snapshot, key_state, mujoco, standalone_scene
    from pickup_key import ARM_JOINTS, PickupTrial, THIN_KEY_CLOSED_RAD
    from wrist_observation import WristCamera, PLATFORM_BOUNDS_M, PLATFORM_TOP_M

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "harshdeep"))
sys.path.insert(0, str(REPO / "qian_ying"))
from acoustic_robotics.astra import AstraClient, MODEL as ASTRA_MODEL, decision_schema, image_input
from realtime_reasoning import REALTIME_MODEL, RealtimeTargetClient

MODEL = os.environ.get("QY_REASONING_MODEL", REALTIME_MODEL)
from acoustic_robotics.contracts import Action, Decision, Phase
from hebbian_rua.client.environment import load_environment


ALLOWED_ACTIONS = {
    Action.MOVE, Action.OPEN_GRIPPER, Action.CLOSE_GRIPPER, Action.REASSESS,
    Action.VERIFY, Action.ABORT,
}
OPEN_RAD = 0.85
SLIDE_PRESS_HEIGHT_M = .035
EDGE_PRESSURE_RAMP_START_M = .194
EDGE_PRESSURE_RAMP = .12
HANDLE_RELEASE_HEIGHT_M = .0375
VERIFY_TOOL_HEIGHT_M = .105
HANDLE_WRIST_ROLL_DEG = -40.
TRANSVERSE_WRIST_ROLL_DEG = -25.
DESIRED_GRASP_EDGE_ANGLE_DEG = 90.
GRASP_ANGLE_TOLERANCE_DEG = 5.
INSTRUCTIONS = """You are the movement reasoning controller for a simulated SO-101.
Goal: slide the designated key toward the near platform edge with the upper fixed
finger, close the lower moving finger underneath the exposed bow, lift, and
verify a firm, perpendicular hold. The desired angle between the gripper's
forward direction projected into the key plane and the selected edge is
90 degrees. Aim to keep it within 5 degrees of perpendicular through closing
and lifting. Decide ONE action from the provided schema on each turn.
Observe the latest state and feedback before the next proposal. You choose the
Cartesian targets and when to open, slide, close, lift, verify, or abort.

Coordinates are absolute gripper_frame_link XYZ in base_link, in metres:
+X forward, +Y left, +Z up. For move_cartesian supply rpy_deg=null; the executor
uses the calibrated top/bottom wrist orientation, solves IK and steps the
position actuators. Your observations are wrist RGB, encoder-equivalent joint
positions and velocities, derived tool and camera poses, commanded setpoints,
and measured workspace calibration. The optional key estimate is computed
from the wrist image and table plane, and can be incomplete when a finger
occludes the key. Judge task progress from visual and robot feedback.
You have no direct finger contact or key retention sensor.
Do not propose a complete pickup routine. Only one Cartesian target or gripper
action per turn. A refused target leaves the arm at its observed posture.
Open the lower finger before the first approach.

The pickup edge is the low-X edge of the platform.
The calibrated wrist is angled down 55 degrees, with the roll in the robot
observation selected to maximize pad alignment. At this
orientation the upper fingertip is near tool X and around 7 mm toward +Y from
the tool. A hover approximately 30 mm above the platform lets the open lower
finger clear the platform. Descend toward the top surface, using wrist imagery
and measured-versus-commanded tool position to judge the upper finger's
engagement with the key. Nominal press height is near the platform top
(using the commanded tool target, not the measured fingertip); adjust in small
increments as necessary. Near the platform, each proposal may descend by
at most 12 mm or move horizontally by at most 16 mm. The commanded tool position and measured position can
differ slightly due to gravity and contacts.

When sliding, preserve contact with the upper face and keep the moving lower
finger open. Move toward -X in measured increments, checking actual key
displacement and bow overhang visually or from the wrist RGB estimate. The
surface-following controller increases the minimum commanded tool height
slightly near the edge to reduce pressure. At the edge, use a separate upward
adjustment to ease upper-finger pressure without lifting it clear of the bow.
Close the lower finger when
the key appears still supported, the upper finger engages it, and the bow overhangs.
Before closing, check the wrist image and the approximate flat-key alignment
estimate. If the key has rotated away from the perpendicular approach, refine
the alignment at hover height or pause and reduce upper pressure before
changing lateral alignment. Sideways motion while pressing and sliding can
rotate the key out of alignment. For a normally placed key, maintain the
calibrated Y while sliding straight toward the edge. The estimate is
based on monocular RGB and can be noisy near an occluded or tilted bow; use
the visible key and gripper geometry to judge whether correction is required.
Close-gripper is one actuator action using the calibrated jaw closing limit.
A measured gripper angle within
0.01 rad of the empty closing setpoint suggests the key slipped out, especially
if the visible key does not move with the gripper. Reopen and reassess when
that happens. Raise the tool gradually to lift the key completely
off the platform. Lift in smooth increments of 8–12 mm. Because the key is
90 mm long, the visible bow can rise while the far tip still lies on the table.
For final verification reach the calibrated minimum verification tool height,
preferably around 90 mm above the platform if the object is held. When the wrist camera and gripper feedback indicate a stable
lift with at least 10 mm clearance and a perpendicular grasp, request final verification. This ends the
trial after a two-second hold. Use reassess for a fresh observation or abort if
evidence is insufficient.

The local executor bounds reachable targets and stops on fixture contact.
Do not use audio to infer exact XYZ. If audio is present, use it as additional
evidence only: the MuJoCo scene itself does not generate acoustic measurements.
The rationale should briefly describe the observed evidence for the next action.
"""


def hull_area(points):
    """Area of a contact-point convex hull in the key plane (a footprint proxy)."""
    ordered = sorted(set(tuple(np.round(point, 5)) for point in points))
    if len(ordered) < 3:
        return 0.

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def half_hull(sequence):
        hull = []
        for point in sequence:
            while len(hull) >= 2 and cross(hull[-2], hull[-1], point) <= 0:
                hull.pop()
            hull.append(point)
        return hull[:-1]

    hull = np.asarray(half_hull(ordered) + half_hull(reversed(ordered)))
    return float(abs(np.sum(hull[:, 0] * np.roll(hull[:, 1], -1)
                            - hull[:, 1] * np.roll(hull[:, 0], -1))) / 2)


def initial_key_pose(perpendicular):
    if not perpendicular:
        return None
    # The bow has the same nominal contact region on the platform, but the
    # key starts crosswise. The slight obliquity allows frictional rotation
    # toward a transverse grasp during sliding.
    yaw = np.deg2rad(120.)
    return [.245 + .029 * np.cos(yaw), -.010 + .029 * np.sin(yaw), .0376,
            np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]


def grasp_alignment_feedback(tool_forward, camera_metadata, perpendicular=False):
    """Approximate planar alignment using the wrist image and measured tool heading."""
    alignment = {
        "target_angle_to_selected_edge_deg": DESIRED_GRASP_EDGE_ANGLE_DEG,
        "target_tolerance_deg": GRASP_ANGLE_TOLERANCE_DEG,
        "estimated_angle_to_selected_edge_deg": None,
        "estimate_source": "wrist_rgb_flat_key_and_tool_forward_kinematics",
    }
    key_estimate = camera_metadata.get("key_estimate", {})
    direction = key_estimate.get("blade_direction_xy")
    if direction is not None and np.linalg.norm(tool_forward[:2]) > 1e-9:
        direction = np.asarray(direction)
        tool_heading = tool_forward[:2] / np.linalg.norm(tool_forward[:2])
        blade_angle = float(np.degrees(np.arccos(np.clip(abs(tool_heading @ direction), 0., 1.))))
        alignment["estimated_angle_to_selected_edge_deg"] = blade_angle if perpendicular else 90. - blade_angle
        alignment["estimate_quality"] = key_estimate.get("orientation_quality", key_estimate.get("quality"))
    return alignment


class AstraMovementAgent:
    """Use the team's native Responses API adapter and decision contract."""

    def __init__(self, client: AstraClient, *, perpendicular=False, hardware_context=None):
        self.client = client
        self.perpendicular = perpendicular
        self.hardware_context = hardware_context

    def payload(self, observation, images, audio=None):
        if len(images) != 1:
            raise ValueError("The movement model requires exactly one wrist RGB image")
        content = [
            {"type": "input_text", "text": json.dumps(observation, allow_nan=False)},
            *(image_input(image) for image in images),
        ]
        if audio is not None:
            content.append({
                "type": "input_audio",
                "audio_url": "data:audio/pcm;base64," + base64.b64encode(audio.pcm16).decode("ascii"),
                "format": {"type": "audio/pcm", "sample_rate": audio.sample_rate},
            })
        setup = (
            "\nPerpendicular grasp setup: the key is placed crosswise to the robot's radial approach, "
            "with nominal bow centre near [0.245,-0.010] m based on manual setup. "
            "Bench calibration places the upper finger on the solid bow at tool X=0.242, Y=-0.014; "
            "small alignment changes are appropriate only when the image clearly requires them. "
            "Slide the bow toward the low-X edge, aim for about 12–15 mm visible overhang, "
            "and align the solid bow across the gripper pads from its long side. "
            "The desired grasp has the tool's longitudinal direction perpendicular to the blade in the key's plane. "
            "Near the edge (X below 0.194 m), slightly raise the tool as you slide to ease pressure. "
            "The calibrated practical closing zone for the tool is X around 0.190–0.194 m. "
            "Do not close immediately after a backward slide: use the wrist image to ensure the bow "
            "is flat and ease the pressure by about 2 mm, then adjust forward about 4 mm if the "
            "jaw would otherwise engage the very edge. Avoid overextending the key."
            if self.perpendicular else
            "\nLong-edge handle setup: the nominal key body starts near [0.265,0] m with the "
            "wide outer edge of the bow facing the robot. Approach perpendicular to that 37 mm "
            "edge (90 degrees to the edge, aiming along the blade toward the tip), with the jaws "
            "pinching the flat upper and lower faces of the handle. A wrist roll of -40 degrees "
            "has been calibrated to reduce key rotation during closing and lifting. "
            "The calibrated initial tool alignment is near X=0.240, Y=-0.006 m, with hover Z=0.065. "
            "The nominal pressing command is Z=0.035 m. Aim for 18–22 mm bow overhang. "
            "With the standard manually placed key, nominal closing alignment is X=0.182, Y=-0.007 m; "
            "check the wrist evidence before selecting it. Near the edge use model-selected slide targets "
            "and the calibrated surface-following height. Before requesting close, command a separate "
            "upward pressure-easing adjustment to about Z=0.0378 m at the chosen X and Y. "
            "If the slide ended farther toward the robot than the calibrated closing alignment, "
            "make a separate small forward correction at the eased height so the lower jaw pinches "
            "the solid handle farther from its outer rim. A 1 mm lateral trim is appropriate only after "
            "easing pressure and when needed to align the solid handle. "
            "Closing at too low a height traps the bow at an angle and the key can slip during lifting. "
            "Confirm the bow is flat enough and the gripper is aligned, then close."
        )
        instructions = INSTRUCTIONS + setup
        if self.hardware_context is not None:
            instructions = INSTRUCTIONS.replace("a simulated SO-101", "a supervised physical SO-101")
            instructions = instructions.replace("The local executor bounds reachable targets and stops on fixture contact.",
                                                  "RUA previews reachable targets and checks robot motion; continue only on fresh wrist and encoder feedback.")
            instructions += "\nUse this surveyed calibration for the physical fixture:\n" + self.hardware_context
        return {
            "model": MODEL,
            "store": False,
            "reasoning": {"effort": "low"},
            "max_output_tokens": 1024,
            "instructions": instructions,
            "input": [{"role": "user", "content": content}],
            "text": {"format": {
                "type": "json_schema", "name": "movement_decision", "strict": True,
                "schema": decision_schema(ALLOWED_ACTIONS),
            }},
        }

    def decide(self, observation, images, audio=None) -> Decision:
        return self.client.respond(self.payload(observation, images, audio))


class ModelMotion:
    """One persistent simulated workbench; no automatic pickup sequence."""

    def __init__(self, model, data, *, perpendicular=False):
        self.perpendicular = perpendicular
        wrist_roll = TRANSVERSE_WRIST_ROLL_DEG if perpendicular else HANDLE_WRIST_ROLL_DEG
        self.trial = PickupTrial(model, data, stop_on_fixture_contact=True,
                                 gripper_force_fraction=.15, wrist_roll_deg=wrist_roll)
        self.model, self.data = model, data
        self.commanded_pose = None
        self.gripper_open = False
        self.gripper_closed = False
        self.trial.phase = "Initial placement"
        self.trial.wait(1.)

    def model_observation(self, camera_metadata):
        """Observation fields reproducible from RUA encoder feedback and wrist RGB."""
        tool = self.data.site(self.trial.tool_id)
        gripper = self.data.joint("arm_gripper")
        tool_forward = tool.xmat.reshape(3, 3)[:, 2]
        return {
            "tool_measured_xyz_m": tool.xpos.tolist(),
            "tool_last_commanded_xyz_m": None if self.commanded_pose is None else self.commanded_pose.tolist(),
            "tool_forward_axis": tool_forward.tolist(),
            "calibrated_wrist_roll_deg": self.trial.wrist_roll_deg,
            "grasp_alignment": grasp_alignment_feedback(tool_forward, camera_metadata, self.perpendicular),
            "joint_names": list(ARM_JOINTS),
            "measured_joints_rad": self.data.qpos[self.trial.qadr].tolist(),
            "measured_joint_velocities_rad_s": self.data.qvel[self.trial.dadr].tolist(),
            "commanded_joints_rad": self.data.ctrl[self.trial.actuators].tolist(),
            "workspace_calibration": {
                "platform_bounds_xy_m": list(PLATFORM_BOUNDS_M),
                "platform_top_m": PLATFORM_TOP_M,
                "pickup_edge_x_m": PLATFORM_BOUNDS_M[0],
                "verification_minimum_tool_height_m": VERIFY_TOOL_HEIGHT_M,
            },
            "gripper_measured_rad": float(gripper.qpos[0]),
            "gripper_commanded_rad": float(self.data.ctrl[self.trial.gripper]),
            "gripper_empty_closed_rad": THIN_KEY_CLOSED_RAD,
            "gripper_position_error_rad": float(gripper.qpos[0] - self.data.ctrl[self.trial.gripper]),
            "gripper_open_commanded": self.gripper_open,
            "gripper_close_commanded": self.gripper_closed,
            "wrist_camera": camera_metadata,
        }

    def observe(self):
        mujoco.mj_forward(self.model, self.data)
        state = key_state(self.model, self.data)
        tool = self.data.site(self.trial.tool_id)
        key = self.data.body("practice_key")
        upper_face = lower_face = False
        local_forward = key.xmat.reshape(3, 3).T @ tool.xmat.reshape(3, 3)[:, 2]
        tangential = np.linalg.norm(local_forward[:2])
        grasp_angle = (
            float(np.degrees(np.arccos(np.clip(abs(local_forward[0]) / tangential, 0., 1.))))
            if tangential > 1e-9 else None
        )
        forces = dict.fromkeys(self.trial.fingers, 0.)
        contact_points = {finger: [] for finger in self.trial.fingers}
        for index, contact in enumerate(self.data.contact[:self.data.ncon]):
            names = [self.trial.geom_names[i] for i in contact.geom]
            if any(name.startswith("key_collision_") for name in names):
                local = (contact.pos - key.xpos) @ key.xmat.reshape(3, 3)
                z = local[2]
                upper_face |= self.trial.fixed_finger in names and z > .001
                lower_face |= self.trial.moving_finger in names and z < -.001
                for finger in self.trial.fingers.intersection(names):
                    force = np.zeros(6)
                    mujoco.mj_contactForce(self.model, self.data, index, force)
                    normal = contact.frame[:3] @ key.xmat.reshape(3, 3)
                    forces[finger] += abs(float(force[0] * normal[2]))
                    contact_points[finger].append(local[:2] * 1000.)
        return {
            "simulation_time_s": state["sim_time_s"],
            "tool_measured_xyz_m": tool.xpos.tolist(),
            "tool_last_commanded_xyz_m": None if self.commanded_pose is None else self.commanded_pose.tolist(),
            "key_body_xyz_m": state["position_m"],
            "key_quaternion_wxyz": state["quaternion_wxyz"],
            "key_head_xyz_m": state["head_grasp_site_m"],
            "key_tip_xyz_m": state["tip_site_m"],
            "key_contact_geoms": state["contact_geoms"],
            "upper_face_contact": bool(upper_face),
            "lower_face_contact": bool(lower_face),
            "grasp_angle_in_key_plane_deg": grasp_angle,
            "finger_normal_force_n": forces,
            "finger_contact_hull_mm2": {finger: hull_area(points) for finger, points in contact_points.items()},
            "platform_pickup_edge_xyz_m": state["platform"]["pickup_edge_m"],
            "bow_overhang_m": state["platform"]["bow_overhang_m"],
            "whole_key_clearance_above_platform_m": self.trial.key_clearance(),
            "gripper_measured_rad": float(self.data.joint("arm_gripper").qpos[0]),
            "gripper_commanded_rad": float(self.data.ctrl[self.trial.gripper]),
            "gripper_open_commanded": self.gripper_open,
            "gripper_close_commanded": self.gripper_closed,
            "arm_fixture_contacts": self.trial.fixture_contacts.copy(),
        }

    def validate_move(self, target):
        if target is None or target.rpy_deg is not None:
            raise ValueError("Supply XYZ and null rpy_deg for the calibrated top/bottom wrist")
        goal = np.asarray(target.xyz_m)
        lower, upper = np.array([.175, -.030, .032]), np.array([.265, .030, .140])
        if np.any(goal < lower) or np.any(goal > upper):
            raise ValueError("Target outside the simulated pickup workspace: XYZ bounds [.175,-.03,.032] to [.265,.03,.14]")
        if self.commanded_pose is None and (not self.gripper_open or goal[2] < .055):
            raise ValueError("Open the gripper and approach at a clear hover height first")
        if self.commanded_pose is not None:
            change = goal - self.commanded_pose
            near_surface = min(goal[2], self.commanded_pose[2]) < .045
            if not self.gripper_closed and near_surface:
                if np.linalg.norm(change[:2]) > .016:
                    raise ValueError("Limit near-surface horizontal movement to 16 mm per proposal")
                if change[2] < -.012:
                    raise ValueError("Limit downward motion near the platform to 12 mm per proposal")
        # Solve the requested endpoint before altering the persistent plant.
        self.trial.solve_tool_ik(goal)
        return goal

    def move(self, target):
        goal = self.validate_move(target)
        self.trial.phase = "Model: move Cartesian"
        if self.commanded_pose is None:
            self.trial.move_tool(goal, 2.5)
            self.commanded_pose = goal
            self.trial.wait(.3)
            return "executed"
        start = self.commanded_pose.copy()
        delta = goal - start
        sliding = (not self.gripper_closed and min(start[2], goal[2]) < .045
                   and delta[0] < -.001)
        if sliding:
            self.trial.phase = "Slide key with upper finger"
            # Reproduce the calibrated, mechanically safe near-edge height
            # envelope using commanded coordinates and the fixture survey.
            # The model still selects each slide endpoint and the open/close
            # timing; the executor does not query the key's simulated state.
            distance = np.linalg.norm(delta[:2])
            max_step = .002
        else:
            distance = np.linalg.norm(delta)
            max_step = .012
        segments = max(1, int(np.ceil(round(distance / max_step, 8))))
        for i in range(1, segments + 1):
            waypoint = start + delta * (i / segments)
            if sliding:
                min_height = SLIDE_PRESS_HEIGHT_M + EDGE_PRESSURE_RAMP * max(
                    0., EDGE_PRESSURE_RAMP_START_M - waypoint[0]
                )
                waypoint[2] = max(waypoint[2], min_height)
            self.trial.move_tool(waypoint, .13 if sliding else .4)
            self.commanded_pose = waypoint
            if not sliding:
                self.trial.wait(.12)
        self.trial.wait(.12)
        return "executed"

    def open(self):
        self.trial.phase = "Model: open lower finger"
        self.trial.move_joints(self.data.ctrl[self.trial.actuators].copy(), .7, OPEN_RAD)
        self.trial.wait(.2)
        self.gripper_open, self.gripper_closed = True, False
        self.trial.closing_started = False
        return "executed"

    def close(self):
        if self.gripper_closed:
            raise ValueError("The lower finger has already been commanded closed")
        if not self.gripper_open:
            raise ValueError("Command the gripper open before closing")
        if (not self.perpendicular and self.commanded_pose is not None
                and self.commanded_pose[2] < HANDLE_RELEASE_HEIGHT_M - .0001):
            raise ValueError("Ease the upper finger to the calibrated 37.5 mm tool height before closing the lower finger")
        self.trial.phase = "Model: close lower finger"
        self.trial.closing_started = True
        self.trial.wait(.25)
        for angle in (.7, .5, .35, .2, .1, 0., -.08, THIN_KEY_CLOSED_RAD):
            self.trial.move_joints(self.data.ctrl[self.trial.actuators].copy(), .45, angle)
            self.trial.wait(.15)
            mujoco.mj_forward(self.model, self.data)
        self.gripper_open, self.gripper_closed = False, True
        return "executed"

    def verify(self):
        # Final evaluation only. The model receives no outcome from MuJoCo's
        # key-pose or contact queries, even if verification fails.
        if self.commanded_pose is None or self.commanded_pose[2] < VERIFY_TOOL_HEIGHT_M:
            raise ValueError("Lift the tool to at least 105 mm to clear the 90 mm key's far end before final verification")
        if not self.gripper_closed or self.data.joint("arm_gripper").qpos[0] - THIN_KEY_CLOSED_RAD < .01:
            raise ValueError("Gripper encoder indicates open jaws or almost empty closure; reassess the wrist image and grip")
        self.trial.phase = "Hold lifted key"
        self.trial.hold_steps = self.trial.dual_contact_steps = self.trial.opposed_face_steps = 0
        self.trial.min_hold_clearance = np.inf
        self.trial.wait(2.)
        after = self.observe()
        fraction = self.trial.opposed_face_steps / self.trial.hold_steps
        passed = (fraction >= .95 and self.trial.min_hold_clearance >= .01
                  and after["upper_face_contact"] and after["lower_face_contact"]
                  and "platform_top" not in after["key_contact_geoms"]
                  and not self.trial.fixture_contacts)
        blade_angle = after["grasp_angle_in_key_plane_deg"]
        # The wide outer edge of the handle runs transverse to the blade.
        edge_angle = (blade_angle if self.perpendicular else 90. - blade_angle) if blade_angle is not None else None
        passed = (passed and edge_angle is not None
                  and edge_angle >= DESIRED_GRASP_EDGE_ANGLE_DEG - GRASP_ANGLE_TOLERANCE_DEG)
        return {
            "status": "verified" if passed else "verification_failed",
            "hold_seconds": self.trial.hold_steps * self.model.opt.timestep,
            "opposing_face_contact_fraction": fraction,
            "minimum_clearance_m": self.trial.min_hold_clearance,
            "grasp_angle_in_key_plane_deg": after["grasp_angle_in_key_plane_deg"],
            "approach_angle_to_selected_edge_deg": edge_angle,
            "finger_normal_force_n": after["finger_normal_force_n"],
            "finger_contact_hull_mm2": after["finger_contact_hull_mm2"],
        }

    def execute(self, decision):
        if decision.action not in ALLOWED_ACTIONS:
            return {"status": "refused", "reason": "Action not allowed in the movement loop"}
        if decision.confidence == "low" and decision.action in {
            Action.MOVE, Action.OPEN_GRIPPER, Action.CLOSE_GRIPPER,
        }:
            return {"status": "refused", "reason": "Low-confidence movement"}
        try:
            match decision.action:
                case Action.MOVE:
                    return {"status": self.move(decision.target)}
                case Action.OPEN_GRIPPER:
                    return {"status": self.open()}
                case Action.CLOSE_GRIPPER:
                    return {"status": self.close()}
                case Action.REASSESS:
                    self.trial.wait(.2)
                    return {"status": "observed"}
                case Action.VERIFY:
                    return self.verify()
                case Action.ABORT:
                    return {"status": "aborted", "reason": decision.rationale}
        except ValueError as error:
            return {"status": "refused", "reason": str(error)}
        except RuntimeError as error:
            # IK refusal before an action or a fixture-contact stop during it.
            status = "stopped" if self.trial.fixture_contacts else "refused"
            return {"status": status, "reason": str(error)}
        raise RuntimeError("Unhandled decision")


def run_model_loop(agent, motion, cameras, out, *, max_actions=40, microphone=None):
    """Each response is executed once, then another observation reaches the API."""
    history = []
    initial = motion.observe()
    for number in range(1, max_actions + 1):
        state_before = motion.observe()
        images = cameras.capture(motion.model, motion.data, estimate_on_plane=not motion.gripper_closed)
        observation = {
            "turn": number,
            "state": motion.model_observation(cameras.metadata),
            "previous_actions": history[-3:],
            "audio_source": "live local microphone" if microphone else "none; silent physics simulation",
            "camera_views": ["wrist"],
        }
        if images:
            (out / f"turn_{number:03d}_wrist.png").write_bytes(images[0])
        audio = microphone.capture(Phase.READY) if microphone else None
        started = time.monotonic()
        decision = agent.decide(observation, images, audio)
        response_ms = round((time.monotonic() - started) * 1000)
        execution = motion.execute(decision)
        record = {
            "turn": number,
            "decision": {
                "action": decision.action.value,
                "target": None if decision.target is None else {
                    "frame": decision.target.frame, "xyz_m": decision.target.xyz_m,
                    "rpy_deg": decision.target.rpy_deg,
                },
                "confidence": decision.confidence, "rationale": decision.rationale,
            },
            "execution": execution,
            "model_observation": observation,
            "state_before": state_before,
            "state_after": motion.observe(),
            "response_ms": response_ms,
        }
        with (out / "model-decisions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        history.append({"decision": record["decision"], "execution": execution})
        print(f"Turn {number}: {decision.action.value} | {execution['status']} ({response_ms} ms)", flush=True)
        if execution["status"] in {"verified", "verification_failed", "aborted", "stopped"}:
            break
    else:
        execution = {"status": "action_budget_exhausted"}
    return {
        "success": execution["status"] == "verified",
        "result": execution,
        "action_count": len(history),
        "initial_state": initial,
        "final_state": motion.observe(),
    }


def configured_client(timeout):
    load_environment()
    load_environment(REPO / "qian_ying/.env")
    key = os.environ.get("OPENAI_API_KEY")
    if not key and sys.stdin.isatty():
        key = getpass.getpass("OpenAI API key (hidden): ")
    if not key or not key.strip():
        raise SystemExit("Set OPENAI_API_KEY in your environment or qian_ying/.env.")
    selected = os.environ.get("QY_REASONING_MODEL", REALTIME_MODEL)
    if selected == REALTIME_MODEL:
        return RealtimeTargetClient(key, timeout=timeout)
    if selected == ASTRA_MODEL:
        return AstraClient(key, timeout=timeout)
    raise ValueError(f"Unsupported QY_REASONING_MODEL: {selected}")


def render_recorded_trial(directory, *, lock_layout="supplied", decisions_file="model-decisions.jsonl"):
    """Render the measured simulation states without calling Astra or stepping physics."""
    with (directory / "trajectory.jsonl").open() as stream:
        samples = [json.loads(line) for line in stream]
    with (directory / decisions_file).open() as stream:
        turns = [json.loads(line) for line in stream]
    if not samples or not turns:
        raise ValueError("The recorded trial has no trajectory or decisions")
    times = np.array([sample["sim_time_s"] for sample in samples])
    if decisions_file == "lock-decisions.jsonl":
        # Early lock trials did not include the simulation clock in their
        # evaluator records. Their saved trajectory still provides the phase.
        turn_end = np.array([turn["evaluation_after"].get("simulation_time_s", np.nan) for turn in turns])
    else:
        turn_end = np.array([turn["state_after"]["simulation_time_s"] for turn in turns])
    model, data = standalone_scene(lock_layout=lock_layout)
    joints = [model.joint("arm_" + name) for name in (*ARM_JOINTS, "gripper")]
    qadr = np.array([joint.qposadr[0] for joint in joints])
    camera = WristCamera(model)
    fps = 15
    process = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", "640x480", "-framerate", str(fps), "-i", "-", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(directory / "wrist_replay.mp4"),
    ], stdin=subprocess.PIPE)
    font = ImageFont.load_default(size=15)

    def restore(sample):
        data.qpos[qadr] = sample["joint_positions_radians"]
        data.joint("key_free").qpos[:] = sample["key_position_m"] + sample["key_quaternion_wxyz"]
        data.ctrl[:] = sample["joint_targets_radians"]
        data.time = sample["sim_time_s"]
        mujoco.mj_forward(model, data)

    def frame(label):
        image = Image.open(io.BytesIO(camera.capture(model, data, estimate_on_plane=False)[0])).convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 25), fill=(15, 24, 35))
        draw.text((10, 4), f"{data.time:.2f} s | wrist | {label}", font=font, fill="white")
        return image

    try:
        for timestamp in np.arange(0., times[-1], 1 / fps):
            index = int(np.searchsorted(times, timestamp))
            index = min(index, len(samples) - 1)
            if index > 0 and abs(times[index - 1] - timestamp) < abs(times[index] - timestamp):
                index -= 1
            sample = samples[index]
            restore(sample)
            if np.isfinite(turn_end).all():
                turn_index = min(int(np.searchsorted(turn_end, sample["sim_time_s"])), len(turns) - 1)
                turn = turns[turn_index]
                action = turn["decision"]["action"].replace("_", " ")
                label = f"Astra {turn['turn']} | {action}"
            else:
                label = sample["phase"]
            process.stdin.write(frame(label).tobytes())
        restore(samples[-1])
        frame("Final recorded state").save(directory / "wrist_final.png")
    finally:
        process.stdin.close()
        status = process.wait()
        camera.close()
    if status:
        raise RuntimeError("Could not encode the wrist replay")
    print(f"Recorded wrist-camera replay: {directory / 'wrist_replay.mp4'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New folder for model decisions, images and outcome")
    parser.add_argument("--verify-api", action="store_true", help="Verify model access and structured responses without moving")
    parser.add_argument("--render-replay", type=Path, help="Render a recorded model-run directory without API calls")
    parser.add_argument("--max-actions", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=60.)
    parser.add_argument("--microphone", action="store_true", help="Opt in to live local audio input")
    parser.add_argument("--device", type=int, help="Microphone device index")
    parser.add_argument("--grasp", choices=("bow-long-edge", "perpendicular", "longitudinal"), default="bow-long-edge",
                        help="Approach the bow's wide outer edge (default), or use the crosswise setup")
    args = parser.parse_args()
    if args.render_replay:
        render_recorded_trial(args.render_replay)
        return
    if args.max_actions < 1 or args.timeout <= 0:
        parser.error("Use a positive action budget and timeout")
    if not args.verify_api and args.output is None:
        parser.error("--output is required for a movement trial")
    client = configured_client(args.timeout)
    print(f"Model access verified: {client.verify_model()}", flush=True)
    if args.verify_api:
        decision = client.respond({
            "model": MODEL,
            "store": False,
            "reasoning": {"effort": "low"},
            "max_output_tokens": 512,
            "input": "Connection check only. Return the reassess action, null target, high confidence, and a brief connectivity rationale.",
            "text": {"format": {
                "type": "json_schema", "name": "connection_check", "strict": True,
                "schema": decision_schema({Action.REASSESS}),
            }},
        })
        if decision.action is not Action.REASSESS:
            raise RuntimeError("Unexpected response to the connection check")
        print("Structured Astra response verified; no robot motion was requested.", flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    perpendicular = args.grasp == "perpendicular"
    model, data = standalone_scene(key_pose=initial_key_pose(perpendicular))
    motion = ModelMotion(model, data, perpendicular=perpendicular)
    cameras = WristCamera(model)
    try:
        with ExitStack() as resources:
            microphone = None
            if args.microphone:
                from acoustic_robotics.live_audio import LiveAudioSession
                microphone = resources.enter_context(
                    LiveAudioSession(args.output / "audio", device=args.device)
                )
            result = run_model_loop(AstraMovementAgent(client, perpendicular=perpendicular), motion, cameras, args.output,
                                    max_actions=args.max_actions, microphone=microphone)
        result.update(model=MODEL, decision_source="live_api", simulated=True,
                      camera="arm_wrist", grasp=args.grasp)
        (args.output / "model-summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k not in {"initial_state", "final_state"}}, indent=2))
    except Exception as error:
        (args.output / "model-summary.json").write_text(json.dumps({
            "success": False, "model": MODEL, "decision_source": "live_api",
            "result": {"status": "stopped", "reason": str(error)},
        }, indent=2) + "\n")
        raise
    finally:
        cameras.close()
        with (args.output / "trajectory.jsonl").open("w", encoding="utf-8") as stream:
            for row in motion.trial.telemetry:
                stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
