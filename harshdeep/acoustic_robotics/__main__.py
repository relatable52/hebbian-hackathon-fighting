"""Offline command-line entry point."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from .agent import DecisionReplayAgent, MockAgent
from .audio import ReplayAudio, SyntheticAudio, list_devices, read_wav, record_microphone, rms_dbfs, wav_bytes
from .astra import AstraAgent, AstraClient
from .contracts import Action, Mode, Observation, Phase
from .controller import Controller, ObservationManager
from .dataset import write_manifest
from .benchmark import evaluation_key, score
from .robot import MockRobot
from .trace import Trace
from .realtime import prepare_recordings, inspect_stream

ROOT = Path(__file__).resolve().parent.parent


def live_session(args):
    from .live_audio import LiveAudioSession, connect_telemetry
    reader = robot = None
    if args.sync_robot or args.robot:
        reader, robot = connect_telemetry(args.rua_api_url, args.robot, no_auth=args.rua_no_auth)
    directory = args.capture_dir or ROOT / "runs" / f"live_{uuid4().hex[:12]}"
    return LiveAudioSession(directory, device=args.device, rate=args.rate,
                            window_s=args.window, reader=reader, robot=robot)


def live_options(parser):
    parser.add_argument("--device", type=int, help="Microphone device index (default input if omitted)")
    parser.add_argument("--rate", type=int, default=48000)
    parser.add_argument("--window", type=float, default=1.0, help="Seconds per fresh audio observation")
    parser.add_argument("--capture-dir", type=Path, help="New directory for continuous audio and timestamp logs")
    parser.add_argument("--sync-robot", action="store_true", help="Record read-only RUA telemetry alongside audio")
    parser.add_argument("--robot", default=None, help="RUA robot ID or alias for read-only telemetry")
    parser.add_argument("--rua-api-url", default=os.environ.get("RUA_API_URL", "https://api.hebbianrobotics.com"))
    parser.add_argument("--rua-no-auth", action="store_true", help="Read an unauthenticated local RUA simulator")


def astra_probe(args):
    phase = Phase(args.phase)
    mode = Mode.AV if phase in (Phase.READY, Phase.PICKUP, Phase.APPROACH) else Mode.AUDIO
    if mode is Mode.AUDIO and (args.image or args.visual_context):
        raise ValueError("Audio-only phases cannot receive visual inputs or context")
    if args.check_handoff and mode is not Mode.AV:
        raise ValueError("A handoff check must start in an audiovisual phase")
    if not args.microphone and (args.sync_robot or args.robot or args.capture_dir or args.device is not None):
        raise ValueError("Live capture and telemetry options require --microphone")
    images = tuple(path.read_bytes() for path in args.image or [])
    source = None if args.microphone else (read_wav(args.wav) if args.wav else SyntheticAudio().capture(phase))
    api_key = os.environ.get("OPENAI_API_KEY") or getpass.getpass("OpenAI API key: ")
    client = AstraClient(api_key, timeout=args.timeout)
    print(f"Model access: {client.verify_model()}", flush=True)
    agent = AstraAgent(client, visual_context=args.visual_context or "")

    def probe(observation, session):
        agent.reset(observation.mode)
        start = time.monotonic_ns()
        decision = agent.decide(observation)
        end = time.monotonic_ns()
        row = {"mode": observation.mode.value, "image_count": len(observation.images),
               "audio_start_monotonic_ns": observation.audio.start_monotonic_ns,
               "audio_end_monotonic_ns": observation.audio.end_monotonic_ns,
               "request_start_monotonic_ns": start, "request_end_monotonic_ns": end,
               "latency_ms": round((end - start) / 1e6), "decision": asdict(decision)}
        print(json.dumps(row, indent=2), flush=True)
        if session:
            with (session.out / "astra_proposals.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(row) + "\n")

    with (live_session(args) if args.microphone else nullcontext()) as session:
        first = session.capture(phase) if session else source
        probe(Observation(phase, mode, first, images), session)
        if args.check_handoff:
            # Live audio keeps streaming during the first API request; capture fresh samples.
            second = session.capture(Phase.LISTEN) if session else source
            probe(Observation(Phase.LISTEN, Mode.AUDIO, second, previous_action=Action.HANDOFF), session)


def capture_live(args):
    if not 0.1 <= args.seconds <= 3600:
        raise ValueError("Capture duration must be between 0.1 and 3600 seconds")
    args.window = min(args.window, args.seconds)
    with live_session(args) as session:
        while session.last_capture_end < args.seconds * session.rate:
            observation = session.capture(Phase.LISTEN)
            print(f"Captured {session.last_capture_end / session.rate:.2f}s | {rms_dbfs(observation):.1f} dBFS", flush=True)


def demo(args):
    source = ReplayAudio([Path(x) for x in args.wav]) if args.wav else SyntheticAudio()
    trace = Trace(args.scenario)
    if args.decisions:
        if args.decisions.resolve() == args.trace.resolve():
            raise ValueError("Decision input and trace output must be different files")
        agent = DecisionReplayAgent(json.loads(args.decisions.read_text(encoding="utf-8")))
    else:
        agent = MockAgent(args.scenario)
    runner = Controller(agent, MockRobot(not args.fail_verification),
                        ObservationManager(source), trace, max_actions=args.max_actions)
    result = runner.run()
    trace.write(args.trace, result)
    for e in trace.events:
        print(f"{e['t_seconds']:7.3f} | {e['phase']:12s} | {e['kind']:6s} | {e['title']}")
    print(f"\nMock outcome: {result.value} | Physical success: not measured")
    print(f"Trace: {args.trace.resolve()}")


def serve(args):
    handler = partial(SimpleHTTPRequestHandler, directory=str(ROOT / "web"))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Offline dashboard: http://127.0.0.1:{args.port}/", flush=True)
        print("Static viewer only; load a JSON trace from a demo run. Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(prog="python -m acoustic_robotics",
                                     description="Acoustic robotics prototype; offline demo and explicit Astra proposal probe.")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="Execute a mock trial")
    d.add_argument("--scenario", choices=["success", "uncertain"], default="success")
    d.add_argument("--trace", type=Path, default=ROOT/"runs"/"trial.json")
    d.add_argument("--wav", nargs="+", help="Optional local PCM16 WAVs (still mock policy)")
    d.add_argument("--decisions", type=Path, help="Replay a JSON array of structured model responses on the mock robot")
    d.add_argument("--fail-verification", action="store_true")
    d.add_argument("--max-actions", type=int, default=10)
    d.set_defaults(func=demo)
    model_probe = sub.add_parser("astra-probe", help="Request a real Astra proposal without executing it")
    model_probe.add_argument("--phase", choices=[p.value for p in Phase if p not in (Phase.COMPLETE, Phase.ABORTED, Phase.VERIFY)], default="listen")
    probe_source = model_probe.add_mutually_exclusive_group()
    probe_source.add_argument("--wav", type=Path, help="Explicitly supplied PCM16 mono WAV; uses synthetic audio by default")
    probe_source.add_argument("--microphone", action="store_true", help="Use the synchronized continuous microphone stream")
    model_probe.add_argument("--image", type=Path, action="append", help="PNG/JPEG observation for an audiovisual phase")
    model_probe.add_argument("--visual-context", help="Calibrated or illustrative context for the audiovisual phase")
    model_probe.add_argument("--check-handoff", action="store_true", help="Repeat the probe in a fresh audio-only request")
    model_probe.add_argument("--timeout", type=float, default=30.0)
    live_options(model_probe)
    model_probe.set_defaults(func=astra_probe)
    live = sub.add_parser("capture-live", help="Record a continuous local audio baseline and optional RUA telemetry")
    live.add_argument("--seconds", type=float, default=30.0)
    live_options(live)
    live.set_defaults(func=capture_live)
    from .hybrid import MODEL_PATH, run_hybrid, open_viewer
    hybrid = sub.add_parser("hybrid-sim", help="Run local SO-101 MuJoCo rehearsal with mixed replay audio")
    hybrid.add_argument("--model-xml", type=Path, default=MODEL_PATH)
    hybrid.add_argument("--ambient", type=Path, required=True)
    hybrid.add_argument("--interaction", type=Path, nargs="+", required=True)
    hybrid.add_argument("--snr", type=float, default=6.0, help="Nominal interaction-to-ambient RMS ratio in dB")
    hybrid.add_argument("--out", type=Path, default=ROOT / "runs" / f"hybrid_{uuid4().hex[:12]}")
    hybrid.add_argument("--timeout", type=float, default=45.0)
    hybrid.add_argument("--offline", action="store_true", help="Use illustrative responses for software verification")
    hybrid.set_defaults(func=run_hybrid)
    from .integrated_setup import SETUPS, run_integrated
    complete = sub.add_parser("full-sim", help="Simulate key pickup, approach, handoff and virtual seating")
    complete.add_argument("--model-xml", type=Path, default=MODEL_PATH)
    complete.add_argument("--ambient", type=Path, required=True)
    complete.add_argument("--interaction", type=Path, nargs="+", required=True)
    complete.add_argument("--snr", type=float, help="Override the selected setup's nominal SNR")
    complete.add_argument("--vision-python", type=Path, help="Python with OpenCV for Amit's calibrated key image detector")
    complete.add_argument("--setup", choices=sorted(SETUPS), default="baseline")
    complete.add_argument("--suite", action="store_true", help="Run all placement/noise/negative cases locally")
    complete.add_argument("--out", type=Path, default=ROOT / "runs" / f"full_{uuid4().hex[:12]}")
    complete.add_argument("--timeout", type=float, default=45.0)
    complete.add_argument("--live", action="store_true", help="Use real Astra decisions and hold on an unapproved virtual move")
    complete.set_defaults(func=run_integrated)
    viewer = sub.add_parser("mujoco-viewer", help="Open the interactive native SO-101 simulation")
    viewer.add_argument("--model-xml", type=Path, default=MODEL_PATH)
    viewer.add_argument("--trial", type=Path, help="Start from the last solved joint pose in a local hybrid report")
    viewer.set_defaults(func=open_viewer)
    s = sub.add_parser("serve", help="Serve static 3D viewer on loopback only")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(func=serve)
    sub.add_parser("devices", help="List microphone devices locally").set_defaults(
        func=lambda args: print(list_devices()))
    r = sub.add_parser("record", help="Explicit microphone acquisition, local WAV only")
    r.add_argument("--device", type=int)
    r.add_argument("--seconds", type=float, default=3)
    r.add_argument("--rate", type=int, default=48000)
    r.add_argument("--out", type=Path, required=True)
    def rec(args):
        if args.out.exists():
            raise ValueError("Output exists; choose another path")
        print("Capturing local microphone audio; no network transfer.", flush=True)
        clip = record_microphone(seconds=args.seconds, rate=args.rate, device=args.device)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(wav_bytes(clip))
        print(f"Saved {args.out}: {clip.duration_s:.2f}s, {clip.sample_rate} Hz, {rms_dbfs(clip):.1f} dBFS")
    r.set_defaults(func=rec)
    noise = sub.add_parser("calibrate-noise", help="Measure ambient noise from a local mono PCM16 WAV")
    noise.add_argument("wav", type=Path)
    noise.add_argument("--out", type=Path, default=ROOT/"runs"/"ambient_profile.json")
    def calibrate_noise(args):
        from .ambient import profile_ambient
        if args.out.resolve() == args.wav.resolve():
            raise ValueError("Profile output must differ from the WAV input")
        result = profile_ambient(read_wav(args.wav))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Ambient profile: {args.out.resolve()}")
        print(json.dumps({k: v for k, v in result.items() if k != "candidate_transient_times_s"}, indent=2))
    noise.set_defaults(func=calibrate_noise)
    a = sub.add_parser("dataset", help="Validate previous acoustic ZIP and generate source-level split")
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=ROOT/"runs"/"dataset_split.json")
    def data(args):
        summary = write_manifest(args.path, args.out)
        print(json.dumps({k:v for k,v in summary.items() if k not in ("reference","heldout")}, indent=2))
        print(f"Manifest: {args.out.resolve()}")
    a.set_defaults(func=data)
    b = sub.add_parser("benchmark", help="Prepare evaluator-only interval IDs or score held-out predictions")
    b.add_argument("manifest", type=Path, help="Private dataset_split.json from dataset command")
    b.add_argument("--predictions", type=Path, help="JSON array of interval_id, label, optional latency_ms")
    b.add_argument("--out", type=Path, default=ROOT/"runs"/"benchmark.json")
    def benchmark(args):
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        result = (score(manifest, json.loads(args.predictions.read_text(encoding="utf-8")))
                  if args.predictions else {"evaluator_only": True, "heldout": evaluation_key(manifest)})
        if args.out.resolve() in {args.manifest.resolve(), args.predictions.resolve() if args.predictions else None}:
            raise ValueError("Output must differ from input files")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(f"{'Score report' if args.predictions else 'Private evaluator key'}: {args.out.resolve()}")
    b.set_defaults(func=benchmark)
    p = sub.add_parser("prepare-replay", help="Decode 18 original videos into local-only PCM WAVs")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT/"data"/"local"/"replay")
    def prep(args):
        manifest = prepare_recordings(args.source, ROOT/"data"/"replay_annotations.json", args.out)
        print(f"Prepared {len(manifest['clips'])} recordings: {args.out.resolve()}")
        print("Load the output folder in the local viewer. Do not commit raw recordings.")
    p.set_defaults(func=prep)
    r = sub.add_parser("stream-replay", help="Replay a local PCM16 WAV at original speed")
    r.add_argument("wav", type=Path)
    r.add_argument("--window", type=float, default=.25)
    r.add_argument("--out", type=Path, default=ROOT/"runs"/"audio_stream.json")
    def stream(args):
        result = inspect_stream(args.wav, args.window, args.out)
        print(f"Streamed {result['frames']} samples at {result['sample_rate']} Hz; log: {args.out.resolve()}")
    r.set_defaults(func=stream)
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
