"""Continuous audio observations using the team's synchronized recorder."""
from __future__ import annotations

import json
import queue
import sys
import threading
import time
import wave
from pathlib import Path

from .audio import PCMBuffer
from .contracts import AudioWindow, Phase

# Both contributions run directly from their own directory, without installation.
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from qian_ying.audio_sync import Clock, ContinuousMicrophone, RobotTelemetry, RuaReader, auth_token, write_jsonl


class LiveAudioSession:
    """Capture and archive every block while the model consumes bounded windows.

    Sample-index timestamps drive the rolling audio window. The original ADC
    timestamps and RUA receipt timestamps remain in separate local logs.
    """

    def __init__(self, out: Path, *, device=None, rate=48000, window_s=1.0,
                 reader=None, robot=None, microphone=None, motion_history=None,
                 block_observer=None):
        if not 8000 <= rate <= 48000 or not .05 <= window_s <= 10:
            raise ValueError("Use 8–48 kHz and 0.05–10 second audio windows")
        if (reader is None) != (robot is None):
            raise ValueError("Select a robot and telemetry reader together")
        self.out, self.device, self.rate = out, device, rate
        self.window_s = window_s
        self.window_frames = round(rate * window_s)
        self.reader, self.robot = reader, robot
        self.motion_history, self.block_observer = motion_history, block_observer
        self.mic = microphone
        self.clock = Clock.now()
        self.buffer = PCMBuffer(rate, window_s + .2)
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.frames = self.blocks = self.audio_errors = self.last_capture_end = 0
        self.first_adc_ns = None
        self.failure = None
        self.telemetry = None
        self.thread = threading.Thread(target=self._record, daemon=True)

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=False)
        self.thread.start()
        try:
            with self.condition:
                if not self.condition.wait_for(lambda: self.frames or self.failure, timeout=5):
                    raise RuntimeError("Microphone did not deliver its first audio block")
                self._check()
            if self.reader is not None:
                self.telemetry = RobotTelemetry(self.reader, self.robot, self.clock, self.out / "robot_events.jsonl",
                                                motion_history=self.motion_history)
                self.telemetry.start()
                if not self.telemetry.ready.wait(timeout=15):
                    raise RuntimeError("RUA telemetry did not deliver arm state")
                self._check()
            return self
        except BaseException:
            self.close(partial=True)
            raise

    def _record(self):
        try:
            if self.mic is None:
                self.mic = ContinuousMicrophone(device=self.device, rate=self.rate, block_ms=20)
            with wave.open(str(self.out / "audio.wav"), "wb") as wav, \
                    (self.out / "audio_blocks.jsonl").open("w", encoding="utf-8", buffering=1) as log:
                wav.setparams((1, 2, self.rate, 0, "NONE", "not compressed"))
                last_block = time.monotonic()
                with self.mic:
                    while not self.stop.is_set():
                        try:
                            block = self.mic.read(timeout=.25)
                        except queue.Empty:
                            if time.monotonic() - last_block > 2:
                                raise RuntimeError("Continuous microphone stopped delivering audio")
                            continue
                        last_block = time.monotonic()
                        self._save(block, wav, log)
                        if self.block_observer is not None:
                            self.block_observer(block)
                        self._check()
                for block in self.mic.remaining():
                    self._save(block, wav, log)
                    if self.block_observer is not None:
                        self.block_observer(block)
                self._check()
        except Exception as error:
            with self.condition:
                self.failure = str(error)
                self.condition.notify_all()

    def _save(self, block, wav, log):
        if block.frames <= 0 or len(block.pcm16) != block.frames * 2:
            raise RuntimeError("Microphone returned an invalid PCM block")
        with self.condition:
            if self.first_adc_ns is None:
                self.first_adc_ns = block.adc_start_ns
            start = self.first_adc_ns + round(self.frames / self.rate * 1e9)
            write_jsonl(log, {**self.clock.stamp(block.adc_start_ns), "start_frame": self.frames,
                              "frames": block.frames, "end_monotonic_ns": block.adc_start_ns + round(block.frames / self.rate * 1e9),
                              "sample_clock_start_monotonic_ns": start, "callback_monotonic_ns": block.callback_ns,
                              "timestamp_source": block.timestamp_source, "status": block.status,
                              "reported_portaudio_start_ns": block.reported_portaudio_start_ns})
            wav.writeframesraw(block.pcm16)
            self.buffer.append(block.pcm16, start)
            self.frames += block.frames
            self.blocks += 1
            self.audio_errors += bool(block.status)
            self.condition.notify_all()

    def _check(self):
        if self.failure:
            raise RuntimeError(self.failure)
        if self.audio_errors or (self.mic and self.mic.dropped_blocks):
            raise RuntimeError("Microphone reported missing or interrupted audio")
        if self.telemetry and (self.telemetry.failure or self.telemetry.disconnects):
            raise RuntimeError("RUA telemetry was interrupted")

    def capture(self, phase: Phase) -> AudioWindow:
        """Return a fresh observation window; the recorder never pauses for inference."""
        with self.condition:
            if not self.condition.wait_for(
                lambda: self.failure or self.stop.is_set() or self.frames >= self.last_capture_end + self.window_frames,
                timeout=self.window_s + 5,
            ):
                raise RuntimeError("Timed out waiting for a fresh audio observation")
            self._check()
            if self.stop.is_set():
                raise RuntimeError("Audio recording has stopped")
            end_frame = self.frames
            start_frame = end_frame - self.window_frames
            pcm = self.buffer.latest(self.window_s).pcm16
            if len(pcm) != 2 * self.window_frames:
                raise RuntimeError("Incomplete rolling audio window")
            begin = self.first_adc_ns + round(start_frame / self.rate * 1e9)
            end = self.first_adc_ns + round(end_frame / self.rate * 1e9)
            self.last_capture_end = end_frame
            with (self.out / "observation_windows.jsonl").open("a", encoding="utf-8") as log:
                write_jsonl(log, {"phase": phase.value, "start_frame": start_frame, "end_frame": end_frame,
                                  "start_monotonic_ns": begin, "end_monotonic_ns": end})
            return AudioWindow(pcm, self.rate, begin, end, "microphone")

    def close(self, *, partial=False):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            self.failure = "Microphone consumer did not stop before timeout"
        if self.telemetry:
            self.telemetry.close()
        dropped = self.mic.dropped_blocks if self.mic else 0
        partial = bool(partial or not self.frames or self.failure or self.audio_errors or dropped or
                       (self.telemetry and (self.telemetry.failure or self.telemetry.disconnects or not self.telemetry.ready.is_set())))
        metadata = {"status": "partial" if partial else "complete", "sample_rate": self.rate, "channels": 1,
                    "microphone": self.mic.device if self.mic else self.device,
                    "frames": self.frames, "blocks": self.blocks, "duration_s": self.frames / self.rate,
                    "clock_anchor": self.clock.stamp(self.clock.monotonic_ns), "audio_first_adc_monotonic_ns": self.first_adc_ns,
                    "dropped_audio_blocks": dropped, "audio_status_events": self.audio_errors,
                    "failure": self.failure, "robot_id": self.robot,
                    "robot_events": self.telemetry.events_written if self.telemetry else 0,
                    "robot_state_received": self.telemetry.ready.is_set() if self.telemetry else False,
                    "robot_disconnects": self.telemetry.disconnects if self.telemetry else 0}
        (self.out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Saved continuous capture to {self.out} ({metadata['status']})", flush=True)
        return partial

    def __exit__(self, exc_type, *exc):
        if self.close(partial=exc_type is not None) and exc_type is None:
            raise RuntimeError("Continuous capture was incomplete; inspect metadata.json")


def connect_telemetry(api_url, robot, *, no_auth=False):
    reader = RuaReader(api_url, None if no_auth else auth_token(api_url))
    return reader, reader.select(robot)
