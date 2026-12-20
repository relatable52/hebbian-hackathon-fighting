"""Continue a wrist-only Astra pickup into an observed padlock approach."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .key_sim import LOCK_LAYOUTS, mujoco, standalone_scene
from .model_pickup import (AstraMovementAgent, ModelMotion, WristCamera, configured_client,
                           run_model_loop, render_recorded_trial, MODEL, image_input)
from .pickup_key import top_bottom_tool_rotation
from .lock_vision import locate_lock_rgb, held_tip_rgb

INSTRUCTIONS = """You control an SO-101 already holding the designated key. Locate the red visible
padlock beside the key platform using its only arm-mounted wrist RGB camera.
Then move the held key tip to a safe hover above the observed key slot. The
key must remain grasped. This task ends before insertion or rotation of the lock.
Choose ONE next action per observation. You have the measured robot joints,
tool pose, gripper encoder, wrist image, calibrated camera pose, and surveyed
lock-top height. The lock's horizontal location must be established from the
wrist image, and its estimate may be absent if out of view. A prior detection
is included as a visual memory when available; confirm it from a closer view.
The held-tip estimate uses wrist RGB and an approximate measured key protrusion;
it can be inaccurate if the key has slipped or is occluded. Use image evidence and
the measured-versus-commanded jaw position to assess retention. Never invent a
slot location if the lock is not visible. Look toward the side of the platform
in +Y, moving in open space with clearance; change camera viewing angle using
reachable wrist pitch/roll. Avoid sweeping the key through the stand or lock.

For move, specify absolute tool XYZ in metres relative to base_link: +X forward,
+Y left, +Z up. Specify down pitch in degrees (0 horizontal, 90 downward) and
radial wrist roll in degrees. Shoulder yaw follows the reachable radial heading
of the tool position; the position controller previews the five-joint target.
Keep moves small (at most 55 mm translation, 25 degrees pitch or roll per turn).
If IK refuses, choose a different reachable position or orientation. Use the
observed lock and key-tip estimates to reduce XY error, keeping the tip roughly
25–40 mm above the slot. This is a pre-insertion staging pose. Align the blade
toward the opening as the reachable wrist posture allows. Do not insert or make
contact. Once a visible slot candidate and visible tip are within approximately
12 mm horizontally and 25–45 mm vertically above the opening, and the jaw gap
supports a retained key, request verify. Avoid unnecessary lowering or wrist
changes when the staging pose is reached. Reassess for a fresh frame, or abort
if evidence is insufficient.
Optional acoustic feedback contains locally detected transients from an actual
microphone. A transient is a cue to reassess, with no spatial coordinates or
guarantee of contact. Ambient microphone sound during simulation is not a
measurement of a virtual collision.
"""

class LockAgent:
    def __init__(self, client, instructions=INSTRUCTIONS):
        self.client = client
        self.instructions = instructions

    def payload(self, observation, image):
        target = {"type": "object", "properties": {
            "xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "pitch_down_deg": {"type": "number"}, "wrist_roll_deg": {"type": "number"}},
            "required": ["xyz_m", "pitch_down_deg", "wrist_roll_deg"], "additionalProperties": False}
        schema = {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["move", "reassess", "verify", "abort"]},
            "target": {"anyOf": [target, {"type": "null"}]},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            "rationale": {"type": "string"}},
            "required": ["action", "target", "confidence", "rationale"], "additionalProperties": False}
        return {"model": MODEL, "store": False, "reasoning": {"effort": "low"},
                "max_output_tokens": 1024, "instructions": self.instructions,
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": json.dumps(observation, allow_nan=False)}, image_input(image)]}],
                "text": {"format": {"type": "json_schema", "name": "lock_approach_decision", "strict": True, "schema": schema}}}

    def decide(self, observation, image):
        decision = self.client.respond_json(self.payload(observation, image))
        if decision["action"] == "move" and decision["target"] is None:
            raise ValueError("A move requires a target")
        if decision["action"] != "move" and decision["target"] is not None:
            raise ValueError("Only move accepts a target")
        return decision


class LockApproach:
    allow_key_contact = False
    roll_bounds = (-140., 60.)
    pitch_bounds = (-15., 90.)

    def __init__(self, pickup, camera, top_z):
        self.pickup, self.camera, self.top_z = pickup, camera, top_z
        self.trial = pickup.trial
        self.model, self.data = pickup.model, pickup.data
        self.pitch, self.roll = 55., pickup.trial.wrist_roll_deg
        self.xyz = pickup.commanded_pose.copy()
        self.last_lock = None
        self.latest_lock = None
        self.latest_tip = None
        self.trial.phase = "Model: lock search"

    def wrist_observation(self, turn):
        image, = self.camera.capture(self.model, self.data, estimate_on_plane=False)
        meta = self.camera.metadata
        position = np.asarray(meta["camera_position_from_forward_kinematics_m"])
        rotation = np.asarray(meta["camera_rotation_from_forward_kinematics"])
        fovy = meta["vertical_fov_deg"]
        rgb = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"))
        tool = self.data.site(self.trial.tool_id)
        detection = locate_lock_rgb(rgb, position, rotation, fovy, self.top_z, (.035, .36, .040, .28))
        self.latest_lock = detection
        if ("slot_xyz_estimate_m" in detection and
                (detection["quality"] == "visible_slot_candidate" or self.last_lock is None
                 or self.last_lock["quality"] != "visible_slot_candidate")):
            self.last_lock = {**detection, "observed_turn": turn}
        tip = held_tip_rgb(rgb, tool.xpos, tool.xmat.reshape(3, 3), position, rotation, fovy)
        self.latest_tip = tip
        state = self.pickup.model_observation(meta)
        state.update(lock_observation=detection, previous_visual_lock=self.last_lock,
                     held_key_tip=tip, lock_top_plane_z_m=self.top_z,
                     commanded_tool_xyz_m=self.xyz.tolist(), commanded_pitch_down_deg=self.pitch,
                     commanded_wrist_roll_deg=self.roll,
                     tool_rotation_from_encoder_kinematics=tool.xmat.reshape(3, 3).tolist(),
                     workspace_bounds_m=[[.08, -.16, .065], [.31, .24, .31]])
        return state, image

    def move(self, target):
        goal = np.asarray(target["xyz_m"], dtype=float)
        pitch, roll = float(target["pitch_down_deg"]), float(target["wrist_roll_deg"])
        if goal.shape != (3,) or not np.isfinite(np.r_[goal, pitch, roll]).all():
            raise ValueError("Provide finite XYZ, pitch and roll")
        if (np.any(goal < [.08, -.16, .065]) or np.any(goal > [.31, .24, .31])
                or not self.pitch_bounds[0] <= pitch <= self.pitch_bounds[1]
                or not self.roll_bounds[0] <= roll <= self.roll_bounds[1]):
            raise ValueError("Target outside calibrated lock-search workspace or wrist range")
        delta = goal - self.xyz
        if np.linalg.norm(delta) > .05501 or abs(pitch - self.pitch) > 25.01 or abs(roll - self.roll) > 25.01:
            raise ValueError("Use smaller translation (55 mm maximum) and wrist changes (25 degrees maximum)")
        if self.data.joint("arm_gripper").qpos[0] - self.data.ctrl[self.trial.gripper] < .01:
            raise ValueError("The measured jaw gap suggests the key may have slipped; reassess")
        count = max(1, int(np.ceil(max(np.linalg.norm(delta)/.012, abs(pitch-self.pitch)/8, abs(roll-self.roll)/8))))
        initial_q = self.data.ctrl[self.trial.actuators].copy()
        steps = []
        for i in range(1, count + 1):
            f = i / count
            point = self.xyz + delta * f
            p = self.pitch + (pitch - self.pitch) * f
            r = self.roll + (roll - self.roll) * f
            rotation = top_bottom_tool_rotation(point, self.trial.pan_origin, r, p)
            try:
                initial_q = self.trial.solve_tool_ik(point, rotation=rotation, initial_q=initial_q)
            except RuntimeError as error:
                raise ValueError("RUA-equivalent IK refused the requested pose; try a different pitch or position") from error
            steps.append((initial_q, point, p, r))
        self.trial.phase = "Model: search/approach lock"
        for q, point, p, r in steps:
            # Smooth small transport steps, with the jaw position held.
            self.trial.move_joints(q, .30)
            self.xyz, self.pitch, self.roll = point, p, r
            self.pickup.commanded_pose = point.copy()
        self.trial.wait(.2)
        return {"status": "executed"}

    def evaluation(self):
        """Independent physics measurements. Never copied into model observations."""
        mujoco.mj_forward(self.model, self.data)
        held = self.pickup.observe()
        key = self.data.body("practice_key")
        tip = self.data.site("key_tip").xpos
        entry = self.data.site("lock_keyway_entry")
        delta = tip-entry.xpos
        rot = key.xmat.reshape(3, 3)
        frame = entry.xmat.reshape(3, 3)
        return {"simulation_time_s": float(self.data.time),
                "tip_xyz_m": tip.tolist(), "slot_xyz_m": entry.xpos.tolist(),
                "tip_lateral_error_m": float(np.linalg.norm(delta[:2])),
                "tip_height_above_slot_m": float(delta[2]),
                "blade_down_angle_deg": float(np.degrees(np.arccos(np.clip(-rot[:, 0] @ frame[:, 2], -1., 1.)))),
                "blade_width_alignment_error_deg": float(np.degrees(np.arccos(np.clip(abs(rot[:, 1] @ frame[:, 0]), 0., 1.)))),
                "opposing_face_contacts": held["upper_face_contact"] and held["lower_face_contact"],
                "key_lock_contacts": [x for x in held["key_contact_geoms"] if x.startswith("lock_")],
                "arm_fixture_contacts": held["arm_fixture_contacts"]}

    def execute(self, decision):
        try:
            action = decision["action"]
            if action == "move":
                if decision["confidence"] == "low":
                    raise ValueError("Low-confidence move; take another observation")
                return self.move(decision["target"])
            if action == "reassess":
                self.trial.wait(.2)
                return {"status": "observed"}
            if action == "abort":
                return {"status": "aborted"}
            if action == "verify":
                if (self.latest_lock is None or self.latest_lock["quality"] != "visible_slot_candidate"
                        or self.latest_tip is None or self.latest_tip["quality"] != "approximate_visible_tip"):
                    raise ValueError("Confirm both the slot candidate and held key tip in a fresh wrist image")
                self.trial.hold_steps = self.trial.opposed_face_steps = 0
                # Final evaluator uses true geometry only after the decision.
                self.trial.phase = "Hold lifted key"
                self.trial.wait(2.)
                metrics = self.evaluation()
                fraction = self.trial.opposed_face_steps / max(1, self.trial.hold_steps)
                passed = (.020 <= metrics["tip_height_above_slot_m"] <= .045
                          and metrics["tip_lateral_error_m"] <= .012 and metrics["blade_down_angle_deg"] <= 45.
                          and fraction >= .95 and metrics["opposing_face_contacts"]
                          and not metrics["key_lock_contacts"] and not metrics["arm_fixture_contacts"])
                return {"status": "verified" if passed else "verification_failed", "hold_seconds": 2.,
                        "opposing_face_contact_fraction": fraction, **metrics}
            raise ValueError("Unknown action")
        except ValueError as error:
            return {"status": "refused", "reason": str(error)}
        except RuntimeError as error:
            return {"status": "stopped", "reason": str(error)}


def restore_pickup(pickup, directory):
    """Restore the actual final state of a previously verified live pickup."""
    summary = json.loads((directory / "model-summary.json").read_text())
    if not summary.get("success") or summary.get("decision_source") != "live_api":
        raise ValueError("Provide a successfully verified live Astra pickup directory")
    sample = json.loads((directory / "trajectory.jsonl").read_text().splitlines()[-1])
    final_decision = json.loads((directory / "model-decisions.jsonl").read_text().splitlines()[-1])
    # Recordings predating the configurable wrist-roll calibration used -25°.
    pickup.trial.wrist_roll_deg = float(final_decision["model_observation"]["state"].get("calibrated_wrist_roll_deg", -25.))
    data = pickup.data
    data.qpos[pickup.trial.qadr] = sample["joint_positions_radians"][:5]
    data.joint("arm_gripper").qpos[0] = sample["joint_positions_radians"][5]
    data.joint("key_free").qpos[:] = sample["key_position_m"] + sample["key_quaternion_wxyz"]
    data.ctrl[:] = sample["joint_targets_radians"]
    data.qvel[:] = 0.
    data.time = 0.
    pickup.commanded_pose = np.asarray(summary["final_state"]["tool_last_commanded_xyz_m"])
    pickup.gripper_closed, pickup.gripper_open = True, False
    pickup.trial.closing_started = True
    pickup.trial.telemetry.clear()
    pickup.trial.steps = 0
    mujoco.mj_forward(pickup.model, data)
    pickup.trial.wait(.15)


def run_approach(agent, motion, output, max_actions, *, audio_monitor=None):
    history = []
    audio_since = time.monotonic_ns()
    for turn in range(1, max_actions + 1):
        state, image = motion.wrist_observation(turn)
        observation = {"turn": turn, "state": state, "camera_views": ["wrist"], "previous_actions": history[-3:],
                       "audio_feedback": audio_monitor.snapshot(audio_since) if audio_monitor else {"status": "unavailable"}}
        (output / f"turn_{turn:03d}_wrist.png").write_bytes(image)
        before = motion.evaluation()
        decision = agent.decide(observation, image)
        audio_since = time.monotonic_ns()
        outcome = motion.execute(decision)
        after = motion.evaluation()
        # An actual simulator collision terminates the benchmark, rather than
        # supplying contact labels or the geometric target to Astra.
        if (not motion.allow_key_contact and after["key_lock_contacts"]
                and outcome["status"] not in {"verified", "verification_failed"}):
            outcome = {"status": "stopped", "reason": "Key contacted fixture before approach verification"}
        with (output / "lock-decisions.jsonl").open("a") as stream:
            stream.write(json.dumps({"turn": turn, "model_observation": observation, "decision": decision,
                                     "execution": outcome, "evaluation_before": before,
                                     "evaluation_after": after}, allow_nan=False) + "\n")
        history.append({"decision": decision, "execution": outcome})
        print(f"Lock turn {turn}: {decision['action']} | {outcome['status']} | {state['lock_observation']['quality']}", flush=True)
        if outcome["status"] in {"verified", "verification_failed", "aborted", "stopped"}:
            break
    else:
        outcome = {"status": "action_budget_exhausted"}
    return {"success": outcome["status"] == "verified", "result": outcome,
            "action_count": len(history), "final_evaluation": motion.evaluation()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--render-replay", type=Path, help="Replay a recorded lock trial from the wrist camera")
    parser.add_argument("--layout", choices=LOCK_LAYOUTS, default="lowered")
    parser.add_argument("--from-pickup", type=Path, help="Start from a verified live pickup; otherwise perform live pickup first")
    parser.add_argument("--max-actions", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=60.)
    args = parser.parse_args()
    if args.render_replay:
        summary = json.loads((args.render_replay / "lock-summary.json").read_text())
        render_recorded_trial(args.render_replay, lock_layout=summary["layout"], decisions_file="lock-decisions.jsonl")
        return
    if args.output is None or args.max_actions < 1 or args.timeout <= 0:
        parser.error("Provide an output directory and positive action budget and timeout")
    args.output.mkdir(parents=True, exist_ok=False)
    client = configured_client(args.timeout)
    print("Model access verified:", client.verify_model(), flush=True)
    model, data = standalone_scene(lock_layout=args.layout)
    pickup = ModelMotion(model, data)
    camera = WristCamera(model)
    try:
        if args.from_pickup:
            restore_pickup(pickup, args.from_pickup)
        else:
            sub = args.output / "pickup"
            sub.mkdir()
            result = run_model_loop(AstraMovementAgent(client), pickup, camera, sub, max_actions=args.max_actions)
            result.update(decision_source="live_api", model=MODEL, simulated=True, camera="arm_wrist", grasp="bow-long-edge")
            (sub / "model-summary.json").write_text(json.dumps(result, indent=2))
            with (sub / "trajectory.jsonl").open("w") as stream:
                for row in pickup.trial.telemetry:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            if not result["success"]:
                (args.output / "lock-summary.json").write_text(json.dumps({"success": False, "result": {"status": "pickup_failed"}}, indent=2))
                print("Pickup verification failed; lock approach not started", flush=True)
                return
        motion = LockApproach(pickup, camera, LOCK_LAYOUTS[args.layout]["top_m"])
        result = run_approach(LockAgent(client), motion, args.output, args.max_actions)
        result.update(model=MODEL, layout=args.layout, decision_source="live_api", started_from_verified_pickup=bool(args.from_pickup))
        (args.output / "lock-summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(json.dumps(result, indent=2), flush=True)
    finally:
        camera.close()
        with (args.output / "trajectory.jsonl").open("w") as stream:
            for row in pickup.trial.telemetry:
                stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
