"""Local calibrated audio event cues for the wrist-guided lock task.

The detector reports acoustic transients, not inferred contact or lock state.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import time

try:
    from .noise_calibration import IDLE, MotionHistory, NoiseProcessor, NoiseProfile
except ImportError:
    from noise_calibration import IDLE, MotionHistory, NoiseProcessor, NoiseProfile
from acoustic_robotics.live_audio import LiveAudioSession


class AcousticEventDetector:
    def __init__(self, profile, motion_at, *, threshold_db=6., cooldown_s=.10, source="live_microphone"):
        if threshold_db <= 0 or cooldown_s < 0:
            raise ValueError("Use a positive event threshold and nonnegative cooldown")
        self.processor = NoiseProcessor(profile, motion_at, event_threshold_db=threshold_db)
        self.cooldown_ns = round(cooldown_s * 1e9)
        self.source = source
        self.events = deque(maxlen=64)
        self.all_events = []
        self.lock = threading.Lock()
        self.last_event_ns = None
        self.last_features = None
        self.windows = 0
        self.received_frames = 0
        self.clock_disagreement_ms = None
        self.failure = None

    def feed(self, pcm16, first_sample_ns):
        started = time.perf_counter_ns()
        windows = list(self.processor.feed(pcm16, first_sample_ns=first_sample_ns))
        self.received_frames += len(pcm16) // 2
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        for window in windows:
            f = window.features
            with self.lock:
                self.windows += 1
                self.last_features = {"profile_status": f["profile_status"],
                                      "noise_profile": f["noise_profile"],
                                      "last_window_end_monotonic_ns": f["analysis_end_monotonic_ns"],
                                      "analysis_motion": f["analysis_motion"]}
                if f["event_candidate"] is not True:
                    continue
                detected = time.monotonic_ns()
                timestamp = f["event_peak_monotonic_ns"]
                if self.last_event_ns is not None and timestamp - self.last_event_ns < self.cooldown_ns:
                    continue
                self.last_event_ns = timestamp
                event = {
                    "kind": "acoustic_transient_candidate", "source": self.source,
                    "event_peak_frame": f["event_peak_frame"], "event_peak_monotonic_ns": timestamp,
                    "window_start_monotonic_ns": f["analysis_start_monotonic_ns"],
                    "window_center_monotonic_ns": f["analysis_center_monotonic_ns"],
                    "window_end_monotonic_ns": f["analysis_end_monotonic_ns"],
                    "detected_monotonic_ns": detected,
                    "event_motion": f["event_motion"], "analysis_motion": f["analysis_motion"],
                    "event_alignment_status": f["event_alignment_status"],
                    "event_peak_noise_profile": f.get("event_peak_noise_profile", f["noise_profile"]),
                    "event_peak_excess_db": f.get("event_peak_excess_db"),
                    "audio_clock_disagreement_ms": self.clock_disagreement_ms,
                    "broadband_excess_db": f.get("excess_db"),
                    "high_frequency_excess_db": f.get("high_frequency_excess_db"),
                    "noise_profile": f["noise_profile"], "analysis_window_ms": f["analysis_window_ms"],
                    "processing_ms": round(elapsed_ms, 3),
                }
                self.events.append(event)
                self.all_events.append(event)
        return elapsed_ms

    def block(self, block):
        expected_ns = (block.adc_start_ns if self.processor.origin is None else
                       self.processor.origin + round(self.received_frames / self.processor.dsp.rate * 1e9))
        disagreement_ns = block.adc_start_ns - expected_ns
        with self.lock:
            self.clock_disagreement_ms = disagreement_ns / 1e6
            # A missing hop invalidates the frame-to-motion alignment. The
            # recorder also reports PortAudio overflows via block.status.
            hop_ns = round(self.processor.dsp.hop / self.processor.dsp.rate * 1e9)
            if block.status or abs(disagreement_ns) > hop_ns:
                self.failure = f"Microphone timing discontinuity: {block.status or f'{self.clock_disagreement_ms:.1f} ms'}"
                raise RuntimeError(self.failure)
        self.feed(block.pcm16, block.adc_start_ns)

    def snapshot(self, since_ns=0):
        with self.lock:
            return {"source": self.source, "status": ("timing_error" if self.failure else
                                                        "active" if self.last_features else "waiting_for_samples"),
                    "analysis_hop_ms": 20, "last_window": self.last_features,
                    "audio_clock_disagreement_ms": self.clock_disagreement_ms, "failure": self.failure,
                    "events": [dict(event) for event in self.events if event["event_peak_monotonic_ns"] >= since_ns]}

    def event_after(self, since_ns):
        with self.lock:
            if self.failure:
                raise RuntimeError(self.failure)
            return next((dict(event) for event in self.events
                         if event["event_peak_monotonic_ns"] >= since_ns), None)


@contextmanager
def continuous_contact_audio(output, profile_path, *, device=None, reader=None, robot=None, arm=None):
    """Archive actual microphone blocks and report calibrated event candidates."""
    import sounddevice as sd

    profile = NoiseProfile.load(profile_path)
    name = sd.query_devices(device, "input")["name"]
    profile.check_input(profile.rate, name, os.environ.get("PULSE_SOURCE"))
    history = MotionHistory(arm or profile.arm, live=True) if reader is not None else None
    if reader is not None and profile.arm is not None and arm is not None and profile.arm != arm:
        raise ValueError("Use a noise profile calibrated on this robot arm")
    detector = AcousticEventDetector(profile, history.at if history else lambda _: IDLE,
                                    source="physical_microphone" if history else "ambient_microphone_no_simulated_contact_audio")
    with LiveAudioSession(Path(output), device=device, rate=profile.rate, reader=reader, robot=robot,
                          motion_history=history, block_observer=detector.block):
        try:
            yield detector
        finally:
            # Keep acoustic event timestamps separate from the original PCM.
            with detector.lock:
                events = list(detector.all_events)
            (Path(output) / "contact_events.json").write_text(json.dumps(events, indent=2) + "\n")
