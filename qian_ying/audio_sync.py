"""Continuous microphone PCM capture and read-only RUA motion telemetry."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import http.client
import json
import math
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import wave


ROOT = Path(__file__).resolve().parent
CLOUD_API = "https://api.hebbianrobotics.com"


@dataclass(frozen=True)
class Clock:
    """Anchor the local monotonic clock to Unix time once per recording."""

    monotonic_ns: int
    unix_ns: int

    @classmethod
    def now(cls):
        before = time.monotonic_ns()
        unix = time.time_ns()
        after = time.monotonic_ns()
        return cls((before + after) // 2, unix)

    def stamp(self, monotonic_ns):
        elapsed = monotonic_ns - self.monotonic_ns
        return {
            "local_monotonic_ns": monotonic_ns,
            "local_unix_nano": str(self.unix_ns + elapsed),
            "recording_time_s": elapsed / 1e9,
        }


@dataclass(frozen=True)
class AudioBlock:
    pcm16: bytes
    frames: int
    adc_start_ns: int
    callback_ns: int
    timestamp_source: str
    status: str
    reported_portaudio_start_ns: int | None = None


class ContinuousMicrophone:
    """Keep one input stream open while consumers handle audio blocks."""

    def __init__(self, *, device=None, rate=48_000, block_ms=20):
        import sounddevice as sd

        if not 8_000 <= rate <= 48_000 or not 10 <= block_ms <= 200:
            raise ValueError("Use 8–48 kHz and 10–200 ms blocks")
        self.rate = rate
        self.device = sd.query_devices(device, "input")["name"]
        self._queue = queue.Queue(maxsize=512)
        self.dropped_blocks = 0
        sd.check_input_settings(device=device, channels=1, dtype="int16", samplerate=rate)
        self._stream = sd.RawInputStream(
            device=device, channels=1, dtype="int16", samplerate=rate,
            blocksize=round(rate * block_ms / 1000), callback=self._callback,
        )

    def _callback(self, data, frames, timing, status):
        received = time.monotonic_ns()
        # PortAudio exposes both timestamps in the same stream clock domain.
        # Translate the ADC time to the local monotonic clock in the callback.
        adc_delay = timing.currentTime - timing.inputBufferAdcTime
        duration_ns = round(frames / self.rate * 1e9)
        reported_start = None
        if math.isfinite(adc_delay) and 0 <= adc_delay <= 10 and timing.inputBufferAdcTime > 0:
            reported_start = received - round(adc_delay * 1e9)
        if reported_start is not None and reported_start + duration_ns <= received:
            start = reported_start
            source = "portaudio_adc"
        else:
            start = received - duration_ns
            source = "callback_estimate"
        block = AudioBlock(bytes(data), frames, start, received, source, str(status), reported_start)
        try:
            self._queue.put_nowait(block)
        except queue.Full:
            self.dropped_blocks += 1

    def __enter__(self):
        try:
            self._stream.start()
        except BaseException:
            self._stream.close()
            raise
        return self

    def __exit__(self, *exc):
        try:
            self._stream.stop()
        finally:
            self._stream.close()

    def read(self, timeout=1.0):
        """Return the next timestamped PCM block for a recorder or reasoning loop."""
        return self._queue.get(timeout=timeout)

    def remaining(self):
        """Drain blocks delivered before the stream was closed."""
        while True:
            try:
                yield self._queue.get_nowait()
            except queue.Empty:
                return


def write_jsonl(handle, row):
    handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def auth_token(api_url):
    if token := os.environ.get("RUA_API_TOKEN"):
        return token
    cli = ROOT / ".rua-cli" / "bin" / "rua"
    executable = str(cli) if cli.is_file() else shutil.which("rua")
    if not executable:
        raise RuntimeError("Install or sign into the RUA CLI, or set RUA_API_TOKEN")
    result = subprocess.run(
        [executable, "auth", "token", "--api-url", api_url],
        capture_output=True, text=True, timeout=15,
    )
    if result.returncode:
        raise RuntimeError("RUA sign-in required. Run .rua-cli/bin/rua auth login")
    return json.loads(result.stdout)["access_token"]


class RuaReader:
    """RUA's public HTTP and SSE endpoints. Requests are all read-only."""

    def __init__(self, api_url, token):
        self.api_url = api_url.rstrip("/")
        self.token = token

    def request(self, path, **headers):
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return urlopen(Request(self.api_url + path, headers=headers), timeout=5)

    def robots(self):
        with self.request("/v1/robots") as response:
            return json.load(response)

    def select(self, name):
        robots = self.robots()
        matches = [r for r in robots if not name or name in (
            r["id"], r.get("alias"), r.get("location_name")
        )]
        if len(matches) != 1:
            raise ValueError("Select one accessible robot with --robot ID; run the robots command first")
        return matches[0]["id"]

    def events(self, robot, cursor=None):
        headers = {"Accept": "text/event-stream"}
        if cursor:
            headers["Last-Event-ID"] = cursor
        return self.request(f"/v1/robots/{quote(robot, safe='')}/events", **headers)


def sse_messages(response):
    """Yield complete SSE messages, including snapshots and stream notices."""
    event, cursor, data = "message", None, []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data or event != "message":
                yield event, cursor, "\n".join(data)
            event, cursor, data = "message", None, []
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event = value
        elif field == "id":
            cursor = value
        elif field == "data":
            data.append(value)


class RobotTelemetry(threading.Thread):
    """Record server state and job changes while microphone capture continues."""

    def __init__(self, reader, robot, clock, path, *, motion_history=None):
        super().__init__(daemon=True)
        self.reader, self.robot, self.clock, self.path = reader, robot, clock, path
        self.stopping = threading.Event()
        self.ready = threading.Event()
        self.events_written = 0
        self.reconnects = 0
        self.disconnects = 0
        self.last_error = None
        self.failure = None
        self.motion_history = motion_history

    def run(self):
        cursor = None
        try:
            with self.path.open("w", encoding="utf-8", buffering=1) as log:
                while not self.stopping.is_set():
                    resumed = cursor is not None
                    rotated = False
                    try:
                        with self.reader.events(self.robot, cursor) as response:
                            for event, event_id, data in sse_messages(response):
                                if self.stopping.is_set():
                                    return
                                received = time.monotonic_ns()
                                if event_id:
                                    cursor = event_id
                                if event == "resync_required":
                                    self._write(log, received, event, cursor, {"detail": data})
                                    break
                                if event == "rua_stream_rotate":
                                    rotated = True
                                    break
                                if event not in {"server", "snapshot"} or not data:
                                    continue
                                payload = json.loads(data)
                                if event == "snapshot" and resumed:
                                    self.disconnects += 1
                                    self._write(log, received, "stream_resync", cursor,
                                                {"detail": "The server supplied a new snapshot instead of replay"})
                                items = payload["items"] if event == "snapshot" else [payload]
                                for item in items:
                                    if item.get("kind") not in {"state", "frame", "job_run_state", "resync_required"}:
                                        continue
                                    self._write(log, received, event, cursor, item)
                                    if item["kind"] == "state":
                                        self.ready.set()
                    except (OSError, URLError, http.client.HTTPException, ValueError) as exc:
                        if self.stopping.is_set():
                            return
                        self.last_error = str(exc)
                        self._write(log, time.monotonic_ns(), "stream_error", cursor,
                                    {"detail": self.last_error})
                    if not self.stopping.is_set():
                        self.reconnects += 1
                        if not rotated:
                            self.disconnects += 1
                        self._write(log, time.monotonic_ns(), "stream_reconnect", cursor,
                                    {"normal_rotation": rotated})
                        self.stopping.wait(0.5)
        except Exception as exc:
            self.failure = str(exc)

    def _write(self, log, received, event, cursor, payload):
        stamp = self.clock.stamp(received)
        write_jsonl(log, {
            **stamp, "event": event, "cursor": cursor,
            "robot_id": self.robot, "payload": payload,
        })
        if self.motion_history is not None:
            self.motion_history.observe(received, event, payload,
                                        received_unix_ns=stamp["local_unix_nano"])
        self.events_written += 1

    def close(self):
        self.stopping.set()
        self.join(timeout=6)
        if self.is_alive():
            self.failure = "Telemetry reader did not stop before the timeout"


def record(args):
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError("--seconds must be positive")
    reader = robot = None
    if not args.audio_only:
        reader = RuaReader(args.api_url, auth_token(args.api_url) if not args.no_auth else None)
        robot = reader.select(args.robot)

    import sounddevice as sd

    profile = motion_history = noise_output = None
    if args.noise_profile:
        from noise_calibration import IDLE, MotionHistory, NoiseOutput, NoiseProfile

        profile = NoiseProfile.load(args.noise_profile)
        input_name = sd.query_devices(args.device, "input")["name"]
        profile.check_input(args.rate, input_name, os.environ.get("PULSE_SOURCE"))
        if reader is not None:
            motion_history = MotionHistory(profile.arm, live=True)

    out = args.out or ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    clock = Clock.now()
    telemetry = None
    frames = blocks = audio_errors = 0
    sample_energy = peak_pcm = 0
    status = "complete"
    first_adc_ns = None
    mic = None

    try:
        mic = ContinuousMicrophone(device=args.device, rate=args.rate, block_ms=args.block_ms)
        with ExitStack() as stack:
            wav = stack.enter_context(wave.open(str(out / "audio.wav"), "wb"))
            log = stack.enter_context((out / "audio_blocks.jsonl").open("w", encoding="utf-8", buffering=1))
            wav.setparams((1, 2, mic.rate, 0, "NONE", "not compressed"))
            if profile is not None:
                lookup = motion_history.at if motion_history else lambda _: IDLE
                noise_output = stack.enter_context(NoiseOutput(out, profile, lookup))

            def save(block):
                nonlocal frames, blocks, audio_errors, first_adc_ns, sample_energy, peak_pcm
                if first_adc_ns is None:
                    first_adc_ns = block.adc_start_ns
                timestamp = clock.stamp(block.adc_start_ns)
                write_jsonl(log, {**timestamp, "start_frame": frames, "frames": block.frames,
                                  "end_monotonic_ns": block.adc_start_ns + round(block.frames / mic.rate * 1e9),
                                  "callback_monotonic_ns": block.callback_ns,
                                  "reported_portaudio_start_ns": block.reported_portaudio_start_ns,
                                  "sample_clock_start_monotonic_ns": first_adc_ns + round(frames / mic.rate * 1e9),
                                  "timestamp_source": block.timestamp_source, "status": block.status})
                wav.writeframesraw(block.pcm16)
                if noise_output is not None:
                    noise_output.feed(block.pcm16, first_adc_ns)
                samples = [value for value, in struct.iter_unpack("<h", block.pcm16)]
                sample_energy += sum(value * value for value in samples)
                peak_pcm = max(peak_pcm, max(abs(value) for value in samples))
                frames += block.frames
                blocks += 1
                audio_errors += bool(block.status)

            try:
                with mic:
                    if reader is not None:
                        telemetry = RobotTelemetry(reader, robot, clock, out / "robot_events.jsonl",
                                                   motion_history=motion_history)
                        telemetry.start()
                    print(f"Recording {mic.device} at {mic.rate} Hz. Ctrl+C to stop.", flush=True)
                    started = time.monotonic()
                    announced = False
                    while args.seconds is None or time.monotonic() - started < args.seconds:
                        try:
                            save(mic.read(timeout=1))
                        except queue.Empty as exc:
                            raise RuntimeError("Microphone stopped delivering audio") from exc
                        if telemetry and telemetry.ready.is_set() and not announced:
                            print(f"Robot {robot} telemetry connected. Start your robot trial now.", flush=True)
                            announced = True
                        if telemetry and not announced and time.monotonic() - started > 15:
                            detail = telemetry.last_error or "No arm state received"
                            raise RuntimeError(f"RUA telemetry unavailable: {detail}")
                        if mic.dropped_blocks:
                            raise RuntimeError("Microphone queue overflowed")
                        if telemetry and telemetry.failure:
                            raise RuntimeError(telemetry.failure)
            except KeyboardInterrupt:
                print("Stopping recording.", flush=True)
            finally:
                for block in mic.remaining():
                    save(block)
    except sd.PortAudioError as exc:
        status = "partial"
        raise RuntimeError(f"Microphone could not stream: {exc}") from exc
    except (OSError, RuntimeError, ValueError, KeyboardInterrupt):
        status = "partial"
        raise
    finally:
        if telemetry:
            telemetry.close()
            if not telemetry.ready.is_set() or telemetry.failure or telemetry.disconnects:
                status = "partial"
        if not frames or audio_errors or (mic and mic.dropped_blocks):
            status = "partial"
        if noise_output is not None and noise_output.processor.output_frames != frames:
            status = "partial"
        rms_dbfs = None
        if frames:
            mean_power = sample_energy / (frames * 32768**2)
            rms_dbfs = round(10 * math.log10(max(mean_power, 1e-12)), 2)
        metadata = {
            "status": status, "robot_id": robot, "microphone": mic.device if mic else args.device,
            "pulse_source": os.environ.get("PULSE_SOURCE"),
            "sample_rate": args.rate, "channels": 1, "frames": frames, "blocks": blocks,
            "duration_s": frames / args.rate, "audio_status_events": audio_errors,
            "audio_rms_dbfs": rms_dbfs,
            "audio_peak_pcm16": peak_pcm,
            "dropped_audio_blocks": mic.dropped_blocks if mic else 0,
            "clock_anchor": clock.stamp(clock.monotonic_ns),
            "audio_first_adc_monotonic_ns": first_adc_ns,
            "robot_events": telemetry.events_written if telemetry else 0,
            "robot_state_received": telemetry.ready.is_set() if telemetry else False,
            "robot_stream_reconnects": telemetry.reconnects if telemetry else 0,
            "robot_stream_disconnects": telemetry.disconnects if telemetry else 0,
            "robot_stream_last_error": telemetry.last_error if telemetry else None,
            "robot_stream_failure": telemetry.failure if telemetry else None,
        }
        if noise_output is not None:
            metadata["noise_profile"] = str(args.noise_profile)
            metadata["filtered_audio_frames"] = noise_output.processor.output_frames
            metadata["noise_windows_by_profile"] = dict(noise_output.counts)
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {frames / args.rate:.2f} s of audio to {out} ({status}).", flush=True)
        if rms_dbfs is not None:
            print(f"Audio level: {rms_dbfs:.1f} dBFS RMS, peak {peak_pcm}/32768", flush=True)
    if status != "complete":
        raise RuntimeError("Recording has missing audio or telemetry; inspect metadata.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("devices", help="List audio devices")
    robots = sub.add_parser("robots", help="List robots available to your RUA account")
    capture = sub.add_parser("record", help="Record continuous audio and RUA state/job events")
    for command in (robots, capture):
        command.add_argument("--api-url", default=os.environ.get("RUA_API_URL", CLOUD_API))
        command.add_argument("--no-auth", action="store_true", help="Use an unauthenticated local RUA server")
    capture.add_argument("--robot", default=os.environ.get("RUA_ROBOT"))
    capture.add_argument("--device", type=int, help="Microphone index from devices")
    capture.add_argument("--rate", type=int, default=48_000)
    capture.add_argument("--block-ms", type=int, default=20)
    capture.add_argument("--seconds", type=float, help="Stop after a fixed duration")
    capture.add_argument("--out", type=Path, help="Create a new recording directory")
    capture.add_argument("--audio-only", action="store_true", help="Test microphone without connecting to RUA")
    capture.add_argument("--noise-profile", type=Path, help="Enable calibrated streaming audio enhancement")
    calibrate = sub.add_parser("calibrate", help="Learn noise profiles from idle and no-contact movement recordings")
    calibrate.add_argument("--idle", type=Path, nargs="+", required=True)
    calibrate.add_argument("--motion", type=Path, nargs="+", required=True)
    calibrate.add_argument("--arm", help="Arm role when the robot has more than one arm")
    calibrate.add_argument("--out", type=Path, required=True)
    analyze = sub.add_parser("analyze", help="Apply a noise profile to an existing synchronized recording")
    analyze.add_argument("recording", type=Path)
    analyze.add_argument("--noise-profile", type=Path, required=True)
    analyze.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "devices":
            import sounddevice as sd
            print(sd.query_devices())
        elif args.command == "robots":
            reader = RuaReader(args.api_url, None if args.no_auth else auth_token(args.api_url))
            for robot in reader.robots():
                print(robot["id"], robot.get("alias") or "", robot.get("location_name") or "", robot["readiness"])
        elif args.command == "calibrate":
            from noise_calibration import calibration_profile

            profile = calibration_profile(args.idle, args.motion, arm=args.arm)
            profile.save(args.out)
            print(f"Saved {len(profile.motion_vectors)} motor-noise templates to {args.out}")
        elif args.command == "analyze":
            from noise_calibration import NoiseProfile, analyze_recording

            out = args.out or args.recording / "calibrated"
            analyze_recording(args.recording, NoiseProfile.load(args.noise_profile), out)
            print(f"Saved filtered audio and acoustic features to {out}")
        else:
            record(args)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
