"""Complete correct-key workcell rehearsal with a schematic key and receiving slot.

The geometry and virtual grasp are for the local simulator only. The real
fixture's dimensions, clearances and contact behavior remain to be measured.
"""
from __future__ import annotations

import getpass
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from xml.etree import ElementTree as ET

from .astra import AstraAgent, AstraClient, MODEL
from .audio import read_wav, wav_bytes
from .contracts import Action, AudioWindow, CartesianTarget, Decision, Mode, Observation, Phase
from .hybrid import ROOT, SimArm, mix_recording


# Deliberately schematic dimensions in metres, chosen for the simulated arm.
PICKUP = (.190, -.105, .065)
PICKUP_ABOVE = (.190, -.105, .078)
SLOT_XY = (.230, 0.0)
SLOT_TOP = .050
SLOT_BOTTOM = .020
SLOT_HALF_XY = (.0035, .0060)
HOVER = (*SLOT_XY, .078)
PARTIAL = (*SLOT_XY, .067)
SEATED = (*SLOT_XY, .056)
HEAD_Z = .006
BLADE_TIP = .026
RPY = (180.0, 0.0, 90.0)


def _box(parent, name, pos, size, rgba):
    ET.SubElement(parent, "geom", name=name, type="box", pos=" ".join(map(str, pos)),
                  size=" ".join(map(str, size)), rgba=rgba, contype="0", conaffinity="0")


def build_scene(root, world):
    x, y = SLOT_XY
    _box(world, "lock_base", (x, y, .004), (.044, .034, .004), ".08 .10 .13 1")
    _box(world, "white_bracket_left", (x-.036, y, .025), (.005, .028, .021), ".94 .94 .90 1")
    _box(world, "white_bracket_right", (x+.036, y, .025), (.005, .028, .021), ".94 .94 .90 1")
    _box(world, "white_bracket_crossbar", (x, y, .013), (.036, .025, .004), ".94 .94 .90 1")
    # Inverted translucent practice-lock surrogate, open rectangular channel.
    outer_x, outer_y = .025, .016
    sx, sy = SLOT_HALF_XY
    for sign, suffix in ((-1, "neg"), (1, "pos")):
        _box(world, f"red_lock_x_{suffix}", (x+sign*(outer_x+sx)/2, y, .032),
             ((outer_x-sx)/2, outer_y, .017), ".75 .08 .17 .66")
        _box(world, f"red_lock_y_{suffix}", (x, y+sign*(outer_y+sy)/2, .032),
             (sx, (outer_y-sy)/2, .017), ".75 .08 .17 .66")
        # Metal top plates surround the same rectangular virtual opening.
        _box(world, f"slot_plate_x_{suffix}", (x+sign*(.017+sx)/2, y, .0495),
             ((.017-sx)/2, .012, .0005), ".66 .69 .72 1")
        _box(world, f"slot_plate_y_{suffix}", (x, y+sign*(.012+sy)/2, .0495),
             (sx, (.012-sy)/2, .0005), ".66 .69 .72 1")
    _box(world, "channel_bottom", (x, y, SLOT_BOTTOM-.002), (.025, .016, .002), ".3 .12 .18 1")
    for sign in (-1, 1):
        ET.SubElement(world, "geom", name=f"shackle_leg_{sign}", type="capsule", size=".0025",
                      fromto=f"{x+sign*.014} {y} .022 {x+sign*.014} {y} .009", rgba=".65 .67 .7 1", contype="0", conaffinity="0")
    ET.SubElement(world, "geom", name="shackle_arch", type="capsule", size=".0025",
                  fromto=f"{x-.014} {y} .009 {x+.014} {y} .009", rgba=".65 .67 .7 1", contype="0", conaffinity="0")
    px, py, pz = PICKUP
    _box(world, "key_holder_base", (px, py, .006), (.027, .025, .006), ".12 .15 .19 1")
    for sign in (-1, 1):
        _box(world, f"key_holder_riser_{sign}", (px+sign*.011, py, .025), (.005, .013, .015), ".35 .39 .42 1")
    key = ET.SubElement(world, "body", name="designated_key", mocap="true", pos=f"{px} {py} {pz}", quat="0 .7071067812 .7071067812 0")
    _box(key, "key_head", (0, 0, 0), (.010, .0038, HEAD_Z), ".7 .72 .75 1")
    _box(key, "key_blade", (0, 0, (HEAD_Z+BLADE_TIP)/2), (.0045, .0017, (BLADE_TIP-HEAD_Z)/2), ".8 .82 .84 1")
    gripper = root.find(".//body[@name='gripper_link']")
    ET.SubElement(gripper, "geom", name="microphone_earbud", type="ellipsoid", pos=".027 .016 -.058",
                  size=".008 .006 .009", rgba=".95 .97 1 1", contype="0", conaffinity="0")
    _box(gripper, "microphone_stem", (.027, .016, -.047), (.003, .003, .007), ".95 .97 1 1")
    ET.SubElement(world, "camera", name="overhead_observation", pos=".205 -.045 .45", quat="1 0 0 0", fovy="48")


class FullSetupArm(SimArm):
    def __init__(self, path, *, render=True):
        super().__init__(path, render=render, scene_builder=build_scene)
        self.key_id = self.model.body_mocapid[self.model.body("designated_key").id]
        self.grip_id = self.model.joint("gripper").qposadr[0]
        self.data.qpos[self.grip_id] = .25
        self.held = False
        self.last_trajectory = []
        self.mj.mj_forward(self.model, self.data)
        self.camera.lookat[:] = [.19, -.025, .11]
        self.camera.distance = .65
        self.camera.azimuth = 117
        self.camera.elevation = -35
        self.rotation = self.np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])

    def sync_key(self):
        self.mj.mj_forward(self.model, self.data)
        if self.held:
            self.data.mocap_pos[self.key_id] = self.position()
            self.data.mocap_quat[self.key_id] = self.data.xquat[self.tool]
            self.mj.mj_forward(self.model, self.data)

    def camera_image(self):
        from .hybrid import png_bytes
        self.renderer.update_scene(self.data, camera="overhead_observation")
        return png_bytes(self.renderer.render())

    def solve_pose(self, target, seed):
        from scipy.optimize import least_squares
        np, mj = self.np, self.mj
        candidate = mj.MjData(self.model)
        candidate.qpos[:] = self.data.qpos
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        goal = np.asarray(target, dtype=float)

        def residual(q):
            candidate.qpos[self.qidx] = q
            mj.mj_forward(self.model, candidate)
            rotation = candidate.xmat[self.tool].reshape(3, 3)
            return np.r_[20 * (candidate.xpos[self.tool] - goal), .25 * (rotation - self.rotation).ravel()]

        def check(q):
            residual(q)
            error = np.linalg.norm(candidate.xpos[self.tool] - goal)
            angle = np.degrees(np.arccos(np.clip((np.trace(self.rotation.T @ candidate.xmat[self.tool].reshape(3, 3))-1)/2, -1, 1)))
            return error < .0008 and angle < 1.5

        for initial in (seed, [0, -.3, .2, 1.5, -1.5], [.5, -.3, .2, 1.5, -1.5]):
            result = least_squares(residual, np.clip(initial, lo, hi), bounds=(lo, hi), max_nfev=200)
            if check(result.x):
                return result.x
        raise ValueError("Virtual Cartesian target and downward orientation did not converge")

    def key_geometry(self):
        np = self.np
        rotation = np.zeros(9)
        self.mj.mju_quat2Mat(rotation, self.data.mocap_quat[self.key_id])
        rotation = rotation.reshape(3, 3)
        center = self.data.mocap_pos[self.key_id]
        corners = np.array([[sx*.0045, sy*.0017, z] for sx in (-1, 1) for sy in (-1, 1) for z in (HEAD_Z, BLADE_TIP)])
        world = corners @ rotation.T + center
        inside = []
        for a, b in world.reshape(4, 2, 3):
            if a[2] <= SLOT_TOP:
                inside.append(a)
            if b[2] <= SLOT_TOP:
                inside.append(b)
            if (a[2] - SLOT_TOP) * (b[2] - SLOT_TOP) < 0:
                inside.append(a + (b-a) * (SLOT_TOP-a[2]) / (b[2]-a[2]))
        inserted = float(max(0, SLOT_TOP - world[:, 2].min()))
        slot_clear = bool(not inside or (np.all(np.abs(np.asarray(inside)[:, :2] - SLOT_XY) <= SLOT_HALF_XY)
                                        and world[:, 2].min() >= SLOT_BOTTOM))
        underside = center + rotation[:, 2] * HEAD_Z
        head_gap = float(underside[2] - SLOT_TOP)
        return {"key_held": self.held, "slot_clear": slot_clear, "virtual_depth_mm": inserted * 1000,
                "head_gap_mm": head_gap * 1000, "seated": bool(self.held and slot_clear and inserted >= .019 and abs(head_gap) <= .001)}

    def frames(self, poses, out, ident, *, inserting=False):
        names = []
        self.last_trajectory = []
        for i, (q, jaw) in enumerate(poses):
            self.data.qpos[self.qidx] = q
            self.data.qpos[self.grip_id] = jaw
            self.data.ctrl[:] = self.data.qpos
            self.sync_key()
            if inserting and not self.key_geometry()["slot_clear"]:
                raise ValueError("Virtual key intersects the simplified channel")
            name = f"{ident}_{i:02d}.png"
            (out / name).write_bytes(self.image())
            names.append(name)
            self.last_trajectory.append(self.snapshot())
        return names

    def snapshot(self):
        return {"qpos": self.data.qpos.tolist(), "key_pos": self.data.mocap_pos[self.key_id].tolist(),
                "key_quat": self.data.mocap_quat[self.key_id].tolist()}

    def move(self, xyz, out, ident, *, first=False, inserting=False):
        np = self.np
        qstart = self.data.qpos[self.qidx].copy()
        jaw = float(self.data.qpos[self.grip_id])
        if first:
            end = self.solve_pose(xyz, qstart)
            path = [qstart + (end-qstart) * (t*t*(3-2*t)) for t in np.linspace(0, 1, 20)]
        else:
            begin = self.position()
            count = max(6, int(np.ceil(np.linalg.norm(np.asarray(xyz)-begin)/.004)))
            path = [qstart]
            for target in np.linspace(begin, xyz, count + 1)[1:]:
                path.append(self.solve_pose(target, path[-1]))
        frames = self.frames([(q, jaw) for q in path], out, ident, inserting=inserting)
        return {"status": "kinematic_preview", "frames": frames, "actual_xyz_m": self.position().tolist(),
                "position_error_mm": float(np.linalg.norm(self.position()-xyz)*1000),
                "joint_radians": self.data.qpos[self.qidx].tolist(), "key_held": self.held,
                "trajectory": self.last_trajectory}

    def gripper(self, close, out, ident):
        if close and self.np.linalg.norm(self.position()-self.data.mocap_pos[self.key_id]) > .001:
            raise ValueError("Gripper is outside the virtual pickup tolerance")
        q = self.data.qpos[self.qidx].copy()
        target = .04 if close else 1.25
        frames = self.frames([(q, v) for v in self.np.linspace(self.data.qpos[self.grip_id], target, 14)], out, ident)
        if close:
            self.held = True
            self.sync_key()
            (out / frames[-1]).write_bytes(self.image())
            self.last_trajectory[-1] = self.snapshot()
        return {"status": "gripper_preview", "reason": "Virtual grasp attached" if close else "Gripper open",
                "frames": frames, "joint_radians": q.tolist(), "key_held": self.held,
                "trajectory": self.last_trajectory}


def ambient_window(ambient):
    pcm = ambient.pcm16[:2*ambient.sample_rate]
    now = time.monotonic_ns()
    return AudioWindow(pcm, ambient.sample_rate, now, now + round(len(pcm)/2/ambient.sample_rate*1e9), "ambient_replay")


def ambient_enhancement(ambient, audio, path):
    """Use Qian Ying's processor with an idle-only spectrum, no motor templates."""
    import numpy as np
    repo = ROOT.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from qian_ying.noise_calibration import FEATURE_DIM, IDLE, NoiseProcessor, NoiseProfile, SpectralAnalysis
    dsp = SpectralAnalysis(ambient.sample_rate)
    x = np.frombuffer(ambient.pcm16, dtype="<i2") / 32768
    powers = np.asarray([dsp.spectrum(x[i:i+dsp.length])[1] for i in range(0, len(x)-dsp.length+1, dsp.hop)])
    if len(powers) < 5:
        raise ValueError("Ambient calibration sample is too short")
    profile = NoiseProfile(ambient.sample_rate, None, None, None, np.median(powers, axis=0), np.quantile(powers, .95, axis=0),
                           np.empty((0, FEATURE_DIM)), np.empty((0, dsp.hop+1)))
    processor = NoiseProcessor(profile, lambda timestamp: IDLE)
    windows = list(processor.feed(audio.pcm16, first_sample_ns=audio.start_monotonic_ns)) + list(processor.finish())
    pcm = b"".join(w.filtered_pcm16 for w in windows)
    if len(pcm) != len(audio.pcm16):
        raise RuntimeError("Enhanced audio has incorrect sample count")
    path.write_bytes(wav_bytes(AudioWindow(pcm, audio.sample_rate, audio.start_monotonic_ns, audio.end_monotonic_ns, "ambient_enhanced")))
    return {"profile": "ambient-only idle spectrum", "candidate_windows": sum(bool(w.features["event_candidate"]) for w in windows), "windows": len(windows)}


def run_full(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ambient = read_wav(args.ambient)
    av_audio = ambient_window(ambient)
    mixed = [mix_recording(read_wav(p), ambient, args.snr, offset=i*ambient.sample_rate*5) for i,p in enumerate(args.interaction)]
    if len(mixed) < 2:
        raise ValueError("Provide two interaction excerpts for the simulated insertion sequence")
    arm = FullSetupArm(args.model_xml)
    try:
        report = {"simulation": True, "full_setup": True, "model": MODEL if args.live else "scripted full simulation",
                  "nominal_snr_db": args.snr, "steps": [], "result": "in_progress",
                  "notes": "Actual SO-101 MuJoCo geometry with schematic key, mounting bracket and slot. Virtual grasp and position/orientation IK; geometry-only seating verification. Replay audio, no physical contact or hardware outcome."}
        agent = None
        if args.live:
            key = os.environ.get("OPENAI_API_KEY") or getpass.getpass("OpenAI API key: ")
            client = AstraClient(key, timeout=args.timeout)
            print(f"Model access: {client.verify_model()}", flush=True)
            agent = AstraAgent(client)

        def save():
            (out / "trial.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            template = (ROOT / "web/hybrid_report.html").read_text(encoding="utf-8")
            (out / "index.html").write_text(template.replace("/*TRIAL_DATA*/", json.dumps(report).replace("<", "\\u003c")), encoding="utf-8")

        def scripted(action, xyz=None):
            target = CartesianTarget("base_link", xyz, RPY) if xyz is not None else None
            return Decision(action, "Scripted virtual workcell trajectory", "high", target=target)

        previous = None
        stopped = False

        def stage(label, phase, mode, planned, execute, audio, mix=None, *, manual=False):
            nonlocal previous, stopped
            ident = f"step_{len(report['steps'])+1:02d}"
            image = arm.image()
            (out/f"{ident}.png").write_bytes(image)
            (out/f"{ident}.wav").write_bytes(wav_bytes(audio))
            row = {"label": label, "mode": mode.value, "image": f"{ident}.png", "audio": f"{ident}.wav",
                   "mix": mix, "audio_duration_s": audio.duration_s, "model_image_count": 0,
                   "decision_source": "controller" if manual else ("astra" if agent else "scripted")}
            images = (arm.camera_image(),) if mode is Mode.AV else ()
            if images:
                (out/f"{ident}_camera.png").write_bytes(images[0])
                row["camera_image"] = f"{ident}_camera.png"
            decision = planned
            start = time.monotonic()
            if agent and not manual:
                row["model_image_count"] = len(images)
                if images:
                    target = f"; known virtual waypoint {planned.target.xyz_m} m, rpy_deg {RPY}" if planned.target else ""
                    agent.visual_context = ("Schematic SO-101 correct-key simulation. Known calibrated virtual workcell. "
                                            f"Current planned stage: {label}. Consider action {planned.action.value}{target}. "
                                            "You may stop if uncertain. The controller validates against virtual waypoint and joint limits.")
                agent.reset(mode)
                decision = agent.decide(Observation(phase, mode, audio, images, previous))
            row["latency_ms"] = round((time.monotonic()-start)*1000)
            row["decision"] = asdict(decision)
            if mix:
                file = f"{ident}_filtered.wav"
                row["enhancement"] = ambient_enhancement(ambient, audio, out/file)
                row["filtered_audio"] = file
            approved = decision.action is planned.action and decision.confidence != "low"
            if approved and planned.target:
                approved = (decision.target is not None and math.dist(decision.target.xyz_m, planned.target.xyz_m) <= .0005
                            and decision.target.rpy_deg is not None and math.dist(decision.target.rpy_deg, RPY) <= 1.0)
            if approved:
                try:
                    row["execution"] = execute(ident)
                except ValueError as error:
                    row["execution"] = {"status": "held", "reason": str(error), "frames": []}
                    stopped = True
            else:
                row["execution"] = {"status": "held", "reason": "Astra did not authorize the planned virtual motion", "frames": []}
                # Continue observing without actuation if the model asks to listen/reassess.
                stopped = decision.action not in (Action.LISTEN, Action.REASSESS) or mode is Mode.AV
            previous = decision.action
            if arm.held:
                row["key_held"] = True
                if label in ("Partial insertion", "Seat key"):
                    row["geometry"] = arm.key_geometry()
            report["steps"].append(row)
            save()
            print(f"{label}: {decision.action.value} | {row['execution']['status']}", flush=True)
            return approved and not stopped

        visual_steps = [
            ("Open gripper", Phase.READY, scripted(Action.OPEN_GRIPPER), lambda n: arm.gripper(False, out, n)),
            ("Move above key", Phase.READY, scripted(Action.MOVE, PICKUP_ABOVE), lambda n: arm.move(PICKUP_ABOVE, out, n, first=True)),
            ("Lower to key", Phase.READY, scripted(Action.MOVE, PICKUP), lambda n: arm.move(PICKUP, out, n)),
            ("Grasp designated key", Phase.READY, scripted(Action.CLOSE_GRIPPER), lambda n: arm.gripper(True, out, n)),
            ("Lift key", Phase.PICKUP, scripted(Action.MOVE, PICKUP_ABOVE), lambda n: arm.move(PICKUP_ABOVE, out, n)),
            ("Approach fixture", Phase.PICKUP, scripted(Action.MOVE, HOVER), lambda n: arm.move(HOVER, out, n)),
        ]
        for label, phase, decision, execution in visual_steps:
            if not stage(label, phase, Mode.AV, decision, execution, av_audio):
                report["result"] = "held_before_handoff"
                save()
                return
        stage("Camera off", Phase.HANDOFF, Mode.AUDIO, scripted(Action.HANDOFF),
              lambda n: {"status": "camera_off", "reason": "Fresh audio-only session", "frames": []}, av_audio, manual=True)
        partial_complete = False
        for i in range(2):
            label, target = ("Seat key", SEATED) if partial_complete else ("Partial insertion", PARTIAL)
            audio, mix = mixed[i]
            ok = stage(label, Phase.LISTEN, Mode.AUDIO, scripted(Action.MOVE, target),
                       lambda n, xyz=target: arm.move(xyz, out, n, inserting=True), audio, mix)
            if not ok and stopped:
                break
            if ok:
                partial_complete = True
        geometry = arm.key_geometry()
        report["verification"] = geometry
        report["result"] = "virtual_seating_verified" if geometry["seated"] else "held_without_seating"
        ident = f"step_{len(report['steps'])+1:02d}"
        (out/f"{ident}.png").write_bytes(arm.image())
        (out/f"{ident}.wav").write_bytes(wav_bytes(av_audio))
        report["steps"].append({"label": "Independent geometry check", "mode": "audio_only", "image": f"{ident}.png", "audio": f"{ident}.wav",
                                "model_image_count": 0, "decision_source": "controller", "mix": None, "latency_ms": 0,
                                "audio_duration_s": av_audio.duration_s, "geometry": geometry,
                                "decision": asdict(scripted(Action.VERIFY)), "execution": {"status": report["result"], "frames": [],
                                "reason": f"Virtual depth {geometry['virtual_depth_mm']:.1f} mm; slot clear: {geometry['slot_clear']}"}})
        save()
        print(f"Result: {report['result']} | Report: {out/'index.html'}", flush=True)
    finally:
        arm.close()


def play_full_viewer(model_xml, report):
    """Replay the recorded articulated poses in the native MuJoCo window."""
    import mujoco.viewer

    arm = FullSetupArm(model_xml, render=False)
    trajectory = [frame for step in report["steps"] for frame in step["execution"].get("trajectory", [])]
    state = {"frame": 0, "paused": False}

    def key_callback(key):
        if key == ord(" "):
            state["paused"] = not state["paused"]
        elif key in (ord("R"), ord("r")):
            state.update(frame=0, paused=False)

    print("Full setup: orbit/zoom with mouse, Space pauses playback, R replays, close window to exit.", flush=True)
    with mujoco.viewer.launch_passive(arm.model, arm.data, key_callback=key_callback) as viewer:
        viewer.cam.lookat[:] = arm.camera.lookat
        viewer.cam.distance = arm.camera.distance
        viewer.cam.azimuth = arm.camera.azimuth
        viewer.cam.elevation = arm.camera.elevation
        while viewer.is_running():
            if trajectory and not state["paused"]:
                index = min(state["frame"], len(trajectory)-1)
                frame = trajectory[index]
                with viewer.lock():
                    arm.data.qpos[:] = frame["qpos"]
                    arm.data.mocap_pos[arm.key_id] = frame["key_pos"]
                    arm.data.mocap_quat[arm.key_id] = frame["key_quat"]
                    arm.mj.mj_forward(arm.model, arm.data)
                state["frame"] = index + 1
            viewer.sync()
            time.sleep(.065)
