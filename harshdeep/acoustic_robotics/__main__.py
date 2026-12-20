"""Offline command-line entry point."""
from __future__ import annotations

import argparse
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import DecisionReplayAgent, MockAgent
from .audio import ReplayAudio, SyntheticAudio, list_devices, record_microphone, rms_dbfs, wav_bytes
from .controller import Controller, ObservationManager
from .dataset import write_manifest
from .benchmark import evaluation_key, score
from .robot import MockRobot
from .trace import Trace
from .realtime import prepare_recordings, inspect_stream

ROOT = Path(__file__).resolve().parent.parent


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
                                     description="Offline mock robotics pipeline; no Astra or RUA API calls.")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="Execute a mock trial")
    d.add_argument("--scenario", choices=["success", "uncertain"], default="success")
    d.add_argument("--trace", type=Path, default=ROOT/"runs"/"trial.json")
    d.add_argument("--wav", nargs="+", help="Optional local PCM16 WAVs (still mock policy)")
    d.add_argument("--decisions", type=Path, help="Replay a JSON array of structured model responses on the mock robot")
    d.add_argument("--fail-verification", action="store_true")
    d.add_argument("--max-actions", type=int, default=10)
    d.set_defaults(func=demo)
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
