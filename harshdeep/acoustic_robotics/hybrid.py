"""Local MuJoCo rehearsal with real Astra proposals and replayed acoustic evidence."""
from __future__ import annotations

import getpass
import json
import math
import os
import struct
import time
import zlib
from dataclasses import asdict
from pathlib import Path
from xml.etree import ElementTree as ET

from .astra import AstraAgent, AstraClient, MODEL
from .audio import read_wav, wav_bytes
from .contracts import Action, AudioWindow, Decision, Mode, Observation, Phase


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "data/local/so101-assets/setup/assets/robot/so101/robot-soft-gripper-camera.xml"


def png_bytes(rgb):
    """Encode a MuJoCo RGB render without an additional image dependency."""
    height, width, _ = rgb.shape

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(b"\0" + row.tobytes() for row in rgb)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 3)) + chunk(b"IEND", b""))


def mix_recording(recording: AudioWindow, ambient: AudioWindow, snr_db: float, *, offset=0):
    """Mix at a controlled reference-to-background RMS ratio without clipping."""
    import numpy as np

    if recording.sample_rate != ambient.sample_rate:
        raise ValueError("Interaction and ambient WAVs must use the same sample rate")
    if not math.isfinite(snr_db) or not -30 <= snr_db <= 30:
        raise ValueError("SNR must be between -30 and 30 dB")
    signal = np.frombuffer(recording.pcm16, dtype="<i2").astype(float) / 32768
    noise = np.frombuffer(ambient.pcm16, dtype="<i2").astype(float) / 32768
    if len(noise) < len(signal):
        raise ValueError("Ambient recording must be at least as long as each interaction excerpt")
    start = offset % (len(noise) - len(signal) + 1)
    noise = noise[start:start + len(signal)]
    rms_signal = float(np.sqrt(np.mean(signal ** 2)))
    rms_noise = float(np.sqrt(np.mean(noise ** 2)))
    if min(rms_signal, rms_noise) <= 1e-9:
        raise ValueError("Cannot construct an RMS ratio from silent input")
    signal_gain = rms_noise * 10 ** (snr_db / 20) / rms_signal
    combined = signal * signal_gain + noise
    common_gain = min(1.0, .95 / max(float(np.max(np.abs(combined))), 1e-9))
    pcm = np.rint(combined * common_gain * 32767).astype("<i2").tobytes()
    now = time.monotonic_ns()
    audio = AudioWindow(pcm, recording.sample_rate, now,
                        now + round(len(signal) / recording.sample_rate * 1e9), "mixed_replay")
    return audio, {"nominal_snr_db": snr_db, "signal_gain": signal_gain, "common_gain": common_gain,
                   "ambient_offset_s": start / recording.sample_rate}


class SimArm:
    """Persistent MuJoCo model, simulated free-space targets only."""

    def __init__(self, model_path: Path, *, render=True, scene_builder=None):
        import mujoco as mj
        import numpy as np

        self.mj, self.np = mj, np
        model_path = model_path.resolve()
        root = ET.parse(model_path).getroot()
        root.find("compiler").set("meshdir", str(model_path.parent))
        world = root.find("worldbody")
        visual = ET.SubElement(root, "visual")
        ET.SubElement(visual, "headlight", ambient=".35 .35 .38", diffuse=".75 .75 .75", specular=".1 .1 .1")
        ET.SubElement(world, "light", pos=".1 -.3 .7", dir="0 .35 -1", directional="true", diffuse=".7 .7 .7", castshadow="false")
        ET.SubElement(world, "light", pos=".3 .4 .5", dir="-.2 -.45 -1", directional="true", diffuse=".4 .4 .45", castshadow="false")
        ET.SubElement(world, "geom", name="table_proxy", type="box", pos="0.15 0 -0.022", size="0.35 0.25 0.015", rgba=".18 .22 .28 1")
        if scene_builder is not None:
            scene_builder(root, world)
        else:
            # Visual-only proxy. The physical practice fixture has not been measured.
            ET.SubElement(world, "geom", name="fixture_base_proxy", type="box", pos=".24 0 .006", size=".052 .045 .006", rgba=".2 .24 .3 1", contype="0", conaffinity="0")
            ET.SubElement(world, "geom", name="practice_lock_proxy", type="box", pos=".24 0 .055", size=".025 .016 .033", rgba=".8 .12 .22 .9", contype="0", conaffinity="0")
            ET.SubElement(world, "geom", name="target_marker", type="sphere", pos=".20 0 .15", size=".008", rgba=".1 .8 .8 .7", contype="0", conaffinity="0")
        self.model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.control_qidx = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.joints = [self.model.joint(name).id for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]
        self.qidx = self.model.jnt_qposadr[self.joints]
        self.didx = self.model.jnt_dofadr[self.joints]
        self.limits = self.model.jnt_range[self.joints]
        self.tool = self.model.body("gripper_frame_link").id
        self.data.qpos[self.qidx] = [0, -.8, .45, .93, -1.55]
        self.data.ctrl[:] = self.data.qpos[self.control_qidx]
        mj.mj_forward(self.model, self.data)
        self.renderer = mj.Renderer(self.model, height=360, width=640) if render else None
        self.camera = mj.MjvCamera()
        self.camera.lookat[:] = [.17, 0, .12]
        self.camera.distance = .65
        self.camera.azimuth = 125
        self.camera.elevation = -27

    def close(self):
        if self.renderer is not None:
            self.renderer.close()

    def position(self):
        return self.data.xpos[self.tool].copy()

    def image(self):
        self.renderer.update_scene(self.data, camera=self.camera)
        return png_bytes(self.renderer.render())

    def solve(self, xyz):
        np, mj = self.np, self.mj
        goal = np.asarray(xyz, dtype=float)
        candidate = mj.MjData(self.model)
        candidate.qpos[:] = self.data.qpos
        jac = np.zeros((3, self.model.nv))
        for _ in range(250):
            mj.mj_forward(self.model, candidate)
            error = goal - candidate.xpos[self.tool]
            if np.linalg.norm(error) < .0008:
                return candidate.qpos[self.qidx].copy()
            mj.mj_jacBody(self.model, candidate, jac, None, self.tool)
            j = jac[:, self.didx]
            delta = j.T @ np.linalg.solve(j @ j.T + .0001 * np.eye(3), error)
            candidate.qpos[self.qidx] = np.clip(candidate.qpos[self.qidx] + np.clip(delta, -.1, .1),
                                                  self.limits[:, 0], self.limits[:, 1])
        raise ValueError("Target did not converge within the simulator's joint limits")

    def apply(self, decision: Decision, out: Path, ident: str):
        """Preview only an accepted position-only proposal on the local plant."""
        if decision.action is not Action.MOVE:
            return {"status": "no_cartesian_motion", "frames": [], "actual_xyz_m": self.position().tolist()}
        target = decision.target
        if decision.confidence == "low" or target.rpy_deg is not None:
            return {"status": "held", "reason": "Low confidence or unsupported orientation in this rehearsal", "frames": []}
        try:
            qgoal = self.solve(target.xyz_m)
        except ValueError as error:
            return {"status": "held", "reason": str(error), "frames": []}
        qstart = self.data.qpos[self.qidx].copy()
        # Kinematic preview of the actual articulated geometry and solved joint path.
        frames = []
        for i, t in enumerate(self.np.linspace(0, 1, 25)):
            self.data.qpos[self.qidx] = qstart + (qgoal - qstart) * (t * t * (3 - 2 * t))
            self.mj.mj_forward(self.model, self.data)
            name = f"{ident}_{i:02d}.png"
            (out / name).write_bytes(self.image())
            frames.append(name)
        actual = self.position()
        error = float(self.np.linalg.norm(actual - self.np.asarray(target.xyz_m)))
        return {"status": "kinematic_preview", "frames": frames, "actual_xyz_m": actual.tolist(),
                "position_error_mm": error * 1000, "joint_radians": qgoal.tolist()}


def run_hybrid(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ambient = read_wav(args.ambient)
    interactions = [mix_recording(read_wav(path), ambient, args.snr, offset=i * ambient.sample_rate * 5)
                    for i, path in enumerate(args.interaction)]
    arm = SimArm(args.model_xml)
    try:
        if args.offline:
            agent = None
        else:
            key = os.environ.get("OPENAI_API_KEY") or getpass.getpass("OpenAI API key: ")
            client = AstraClient(key, timeout=args.timeout)
            print(f"Model access: {client.verify_model()}", flush=True)
            agent = AstraAgent(client, visual_context=(
                "Local MuJoCo rehearsal using the actual SO-101 mesh and an uncalibrated red fixture proxy. "
                "The teal marker is the known virtual free-space target [0.20, 0.0, 0.15] m in base_link. "
                "If appropriate, propose move_cartesian to that supplied marker with rpy_deg null; "
                "the local simulator previews position only. No robot or lock contact is occurring."))
        report = {"simulation": True, "model": MODEL if agent else "scripted offline example", "nominal_snr_db": args.snr,
                  "notes": "MuJoCo kinematic preview with pinned SO-101 geometry; schematic fixture, prerecorded audio, no physical outcome.", "steps": []}

        def save():
            (out / "trial.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            template = (ROOT / "web/hybrid_report.html").read_text(encoding="utf-8")
            (out / "index.html").write_text(template.replace("/*TRIAL_DATA*/", json.dumps(report).replace("<", "\\u003c")), encoding="utf-8")

        def step(observation, image, mix, ident):
            (out / f"{ident}.wav").write_bytes(wav_bytes(observation.audio))
            (out / f"{ident}.png").write_bytes(image)
            row = {"mode": observation.mode.value, "audio": f"{ident}.wav", "image": f"{ident}.png",
                   "model_image_count": len(observation.images), "mix": mix}
            start = time.monotonic()
            if agent:
                agent.reset(observation.mode)
                decision = agent.decide(observation)
            elif observation.mode is Mode.AV:
                from .contracts import CartesianTarget
                decision = Decision(Action.MOVE, "Illustrative move to the known virtual marker", "high", target=CartesianTarget("base_link", (.20, 0, .15)))
            else:
                decision = Decision(Action.LISTEN, "Illustrative audio-only response", "medium")
            row.update(decision=asdict(decision), latency_ms=round((time.monotonic() - start) * 1000))
            row["execution"] = arm.apply(decision, out, ident)
            report["steps"].append(row)
            save()
            print(f"{observation.mode.value}: {decision.action.value} | {row['latency_ms']} ms | {row['execution']['status']}", flush=True)
            return decision

        pcm = ambient.pcm16[:2 * ambient.sample_rate]
        now = time.monotonic_ns()
        av_audio = AudioWindow(pcm, ambient.sample_rate, now, now + round(len(pcm) / 2 / ambient.sample_rate * 1e9), "ambient_replay")
        initial_image = arm.image()
        decision = step(Observation(Phase.READY, Mode.AV, av_audio, (initial_image,)), initial_image, None, "av")
        if decision.action is not Action.ABORT and report["steps"][-1]["execution"]["status"] != "held":
            previous = Action.HANDOFF
            for i, (audio, mix) in enumerate(interactions):
                decision = step(Observation(Phase.LISTEN, Mode.AUDIO, audio, previous_action=previous),
                                arm.image(), mix, f"audio_{i+1}")
                if decision.action is Action.ABORT or report["steps"][-1]["execution"]["status"] == "held":
                    break
                previous = decision.action
        save()
        print(f"Local simulation report: {out / 'index.html'}", flush=True)
    finally:
        arm.close()


def open_viewer(args):
    """Open a local interactive MuJoCo window with the same SO-101 workcell."""
    import mujoco.viewer

    report = json.loads(args.trial.read_text(encoding="utf-8")) if args.trial else None
    if report and report.get("integrated_setup"):
        from .integrated_setup import play_integrated_viewer
        play_integrated_viewer(args.model_xml, report)
        return
    if report and report.get("full_setup"):
        from .full_setup import play_full_viewer
        play_full_viewer(args.model_xml, report)
        return
    arm = SimArm(args.model_xml, render=False)
    if report:
        goals = [s["execution"]["joint_radians"] for s in report["steps"]
                 if "joint_radians" in s["execution"]]
        if goals:
            arm.data.qpos[arm.qidx] = goals[-1]
            arm.data.ctrl[:] = arm.data.qpos
            arm.mj.mj_forward(arm.model, arm.data)
    print("Native MuJoCo viewer open. Drag to orbit, scroll to zoom, and close the window to exit.", flush=True)
    mujoco.viewer.launch(arm.model, arm.data)
