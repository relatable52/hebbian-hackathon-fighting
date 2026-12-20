"""Motion-conditioned noise profiles and streaming PCM enhancement for SO-101.

Train only on known idle or no-contact movements. The profile estimates expected
noise; enhanced audio and event scores are evidence for a reasoning model.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import wave

import numpy as np


FEATURE_DIM = 11  # Five positions, five velocities and gripper direction.
MIN_TEMPLATES = 5
MAX_MOTION_DISTANCE = 1.0
SPECTRAL_FLOOR = 1e-12


@dataclass(frozen=True)
class Motion:
    moving: bool
    vector: tuple[float, ...]
    observed_monotonic_ns: int | None = None
    source_unix_nano: str | None = None
    receive_minus_source_ms: float | None = None
    relative_receive_delay_ms: float | None = None


IDLE = Motion(False, (0.0,) * FEATURE_DIM)


class MotionHistory:
    """Match audio times to causal, recent RUA observations on the local clock."""

    def __init__(self, arm=None, *, live=False):
        self.arm = arm
        self.live = live
        self._times = []
        self._states = []
        self._lock = threading.Lock()
        self._last_frame = None
        self._last_jaw = {}
        self._minimum_clock_difference_ms = None

    def _append(self, timestamp, motion):
        self._times.append(timestamp)
        self._states.append(motion)
        if self.live:
            cutoff = bisect_right(self._times, timestamp - 5_000_000_000)
            if cutoff:
                del self._times[:cutoff]
                del self._states[:cutoff]

    def observe(self, timestamp, event, payload, *, received_unix_ns=None):
        with self._lock:
            if event in {"resync_required", "stream_error", "stream_resync", "stream_reconnect"} or payload.get("kind") == "resync_required":
                self._append(timestamp, None)
                self._last_frame = None
                self._last_jaw.clear()
                self._minimum_clock_difference_ms = None
                return
            # Snapshot and replayed initial records may predate the recording.
            if event != "server":
                return
            if payload.get("kind") == "state":
                arms = payload["state"].get("arms", [])
                if self.arm is None and len(arms) == 1:
                    self.arm = arms[0]["arm"]
                arm = next((a for a in arms if a["arm"] == self.arm), None)
                if arm is None or not arm.get("sampled_unix_nano"):
                    self._append(timestamp, None)
                    return
                # Controller samples normally arrive more frequently than
                # aggregate state. Avoid mixing their different jaw units.
                if self._last_frame is not None and timestamp - self._last_frame < 150_000_000:
                    return
                self._sample(timestamp, arm, "measured_joints", "measured_joint_velocities", "gripper_opening",
                             arm.get("sampled_unix_nano"), received_unix_ns)
            elif payload.get("kind") == "frame" and payload.get("arm") == self.arm:
                frame = payload["frame"]["event"]
                if frame.get("kind") == "state":
                    self._last_frame = timestamp
                    self._sample(timestamp, frame, "positions", "velocities", "gripper_angle",
                                 payload["frame"].get("emitted_unix_nano"), received_unix_ns)

    def _sample(self, timestamp, sample, position_key, velocity_key, jaw_key, source_unix_ns, received_unix_ns):
        clock_difference = relative_delay = None
        if source_unix_ns is not None and received_unix_ns is not None:
            # A constant source clock offset cancels in the relative delay.
            # Reject delayed backlogs using the existing 250 ms freshness limit.
            clock_difference = (int(received_unix_ns) - int(source_unix_ns)) / 1e6
            if self._minimum_clock_difference_ms is None:
                self._minimum_clock_difference_ms = clock_difference
            self._minimum_clock_difference_ms = min(self._minimum_clock_difference_ms, clock_difference)
            relative_delay = clock_difference - self._minimum_clock_difference_ms
            if relative_delay > 250:
                self._append(timestamp, None)
                self._last_jaw.clear()
                return
        positions = np.asarray(sample.get(position_key), dtype=float)
        velocities = np.asarray(sample.get(velocity_key), dtype=float)
        if (positions.shape != (5,) or velocities.shape != (5,)
                or not np.isfinite(positions).all() or not np.isfinite(velocities).all()
                or sample.get("fault") or sample.get("mode") not in {"disabled", "holding", "moving"}):
            self._append(timestamp, None)
            return
        jaw = sample.get(jaw_key)
        direction = 0.0
        if jaw is not None and np.isfinite(jaw):
            previous = self._last_jaw.get(jaw_key)
            if previous and 5_000_000 <= timestamp - previous[0] <= 250_000_000:
                speed = (jaw - previous[1]) / ((timestamp - previous[0]) / 1e9)
                if abs(speed) >= 0.05:
                    direction = float(np.sign(speed))
            self._last_jaw[jaw_key] = (timestamp, jaw)
        active = sample.get("active_command")
        gripper_command = isinstance(active, dict) and active.get("command", {}).get("kind") == "gripper"
        moving = bool(sample.get("mode") == "moving" or np.max(np.abs(velocities)) >= 0.03
                      or direction or gripper_command)
        # Use radians and rad/s from either RUA representation. The scales
        # keep position and velocity both relevant to nearest-template matching.
        vector = tuple(np.concatenate((positions / 0.75, velocities / 0.4, [direction])))
        self._append(timestamp, Motion(moving, vector, timestamp,
                                       str(source_unix_ns) if source_unix_ns is not None else None,
                                       clock_difference, relative_delay))

    def at(self, timestamp):
        with self._lock:
            index = bisect_right(self._times, timestamp) - 1
            if index < 0 or timestamp - self._times[index] > 250_000_000:
                return None
            return self._states[index]

    @classmethod
    def from_recording(cls, directory, arm=None):
        history = cls(arm)
        with (directory / "robot_events.jsonl").open() as events:
            for line in events:
                row = json.loads(line)
                history.observe(row["local_monotonic_ns"], row["event"], row["payload"],
                                received_unix_ns=row.get("local_unix_nano"))
        return history


class SpectralAnalysis:
    """40 ms sine-window FFT, 20 ms hop, with power in normalized PCM units."""

    def __init__(self, rate):
        if not isinstance(rate, int) or not 8000 <= rate <= 48000:
            raise ValueError("Expected an 8–48 kHz integer sample rate")
        self.rate = rate
        self.hop = round(rate * 0.02)
        self.length = self.hop * 2
        self.window = np.sin(np.pi * np.arange(self.length) / self.length)
        self.frequency = np.fft.rfftfreq(self.length, 1 / rate)
        self.normalization = self.length * np.sum(self.window**2)

    def spectrum(self, samples):
        spectrum = np.fft.rfft(samples * self.window)
        power = abs(spectrum)**2 / self.normalization
        power[1:-1] *= 2
        return spectrum, power


@dataclass(frozen=True)
class NoiseEstimate:
    median: np.ndarray
    upper: np.ndarray
    kind: str
    matches: int
    distance: float | None = None


@dataclass
class NoiseProfile:
    rate: int
    microphone: str | None
    pulse_source: str | None
    arm: str | None
    idle_median: np.ndarray
    idle_upper: np.ndarray
    motion_vectors: np.ndarray
    motion_power: np.ndarray

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as target:
            np.savez_compressed(target, format_version=1, rate=self.rate,
                                microphone=self.microphone or "", pulse_source=self.pulse_source or "",
                                arm=self.arm or "", idle_median=self.idle_median, idle_upper=self.idle_upper,
                                motion_vectors=self.motion_vectors, motion_power=self.motion_power)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["format_version"]) != 1:
                raise ValueError("Unsupported noise profile version")
            profile = cls(int(data["rate"]), str(data["microphone"]) or None,
                          str(data["pulse_source"]) or None, str(data["arm"]) or None,
                          data["idle_median"], data["idle_upper"], data["motion_vectors"], data["motion_power"])
        bins = SpectralAnalysis(profile.rate).hop + 1
        count = len(profile.motion_vectors)
        if (profile.idle_median.shape != (bins,) or profile.idle_upper.shape != (bins,)
                or profile.motion_vectors.shape != (count, FEATURE_DIM)
                or profile.motion_power.shape != (count, bins) or count < MIN_TEMPLATES):
            raise ValueError("Invalid noise profile dimensions")
        powers = (profile.idle_median, profile.idle_upper, profile.motion_power)
        if not np.isfinite(profile.motion_vectors).all() or any(
                not np.isfinite(p).all() or np.any(p < 0) for p in powers):
            raise ValueError("Invalid noise profile values")
        return profile

    def check_input(self, rate, microphone, pulse_source):
        if rate != self.rate or microphone != self.microphone or pulse_source != self.pulse_source:
            raise ValueError("Noise profile belongs to a different input or sample rate; recalibrate with the selected microphone")

    def estimate(self, motion):
        if motion is None:
            return None
        if not motion.moving:
            return NoiseEstimate(self.idle_median, self.idle_upper, "idle", 0)
        distances = np.sqrt(np.mean((self.motion_vectors - motion.vector)**2, axis=1))
        nearest = np.argsort(distances)[:12]
        nearest = nearest[distances[nearest] <= MAX_MOTION_DISTANCE]
        if len(nearest) < MIN_TEMPLATES:
            return None
        powers = self.motion_power[nearest]
        median = np.maximum(self.idle_median, np.median(powers, axis=0))
        upper = np.maximum(self.idle_upper, np.quantile(powers, 0.95, axis=0))
        return NoiseEstimate(median, upper, "movement", len(nearest), float(distances[nearest[0]]))


def read_recording(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata["status"] != "complete" or metadata.get("dropped_audio_blocks"):
        raise ValueError(f"Incomplete recording: {directory}")
    with wave.open(str(directory / "audio.wav"), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != metadata["sample_rate"]:
            raise ValueError(f"Expected the recorder's mono PCM16 WAV: {directory}")
        pcm = wav.readframes(wav.getnframes())
    if len(pcm) != metadata["frames"] * 2 or not pcm or metadata.get("audio_first_adc_monotonic_ns") is None:
        raise ValueError(f"Recording duration or timestamp mismatch: {directory}")
    expected = 0
    with (directory / "audio_blocks.jsonl").open() as rows:
        for line in rows:
            row = json.loads(line)
            if row["start_frame"] != expected or row.get("status"):
                raise ValueError(f"Discontinuous audio blocks: {directory}")
            expected += row["frames"]
    if expected != metadata["frames"]:
        raise ValueError(f"Audio block count mismatch: {directory}")
    return metadata, pcm


def calibration_profile(idle_dirs, motion_dirs, *, arm=None):
    """Build a baseline from explicitly labeled room/idle and free-space runs."""
    if not idle_dirs or not motion_dirs:
        raise ValueError("Provide idle and no-contact movement recordings")
    if {Path(p).resolve() for p in idle_dirs} & {Path(p).resolve() for p in motion_dirs}:
        raise ValueError("Idle and movement recordings must be separate trials")
    metadata, _ = read_recording(idle_dirs[0])
    rate = metadata["sample_rate"]
    device, pulse = metadata.get("microphone"), metadata.get("pulse_source")
    dsp = SpectralAnalysis(rate)
    idle_power, motion_power, vectors = [], [], []

    for is_motion, directories in ((False, idle_dirs), (True, motion_dirs)):
        for directory in map(Path, directories):
            meta, pcm = read_recording(directory)
            if (meta["sample_rate"], meta.get("microphone"), meta.get("pulse_source")) != (rate, device, pulse):
                raise ValueError("Collect all calibration runs with the same microphone and sample rate")
            history = MotionHistory.from_recording(directory, arm) if meta.get("robot_id") else None
            if is_motion and history is None:
                raise ValueError(f"Movement calibration requires RUA telemetry: {directory}")
            origin = meta["audio_first_adc_monotonic_ns"]
            audio = np.frombuffer(pcm, dtype="<i2").astype(float) / 32768
            selected_count = 0
            for start in range(0, len(audio) - dsp.length + 1, dsp.hop):
                if history:
                    timestamp = origin + round((start + dsp.hop) / rate * 1e9)
                    motion = history.at(timestamp)
                    if motion is None or motion.moving != is_motion:
                        continue
                _, power = dsp.spectrum(audio[start:start + dsp.length])
                if is_motion:
                    motion_power.append(power)
                    vectors.append(motion.vector)
                else:
                    idle_power.append(power)
                selected_count += 1
            if selected_count < MIN_TEMPLATES:
                raise ValueError(f"Too little usable calibration audio in {directory}")
            if history:
                if arm and arm != history.arm:
                    raise ValueError("Use the same arm in all calibration runs")
                arm = history.arm
    if len(idle_power) < MIN_TEMPLATES or len(motion_power) < MIN_TEMPLATES:
        raise ValueError("Collect longer idle and movement calibration recordings")
    return NoiseProfile(rate, device, pulse, arm, np.median(idle_power, axis=0).astype(np.float32),
                        np.quantile(idle_power, 0.95, axis=0).astype(np.float32),
                        np.asarray(vectors, dtype=np.float32), np.asarray(motion_power, dtype=np.float32))


def db(power):
    return float(10 * np.log10(max(float(power), SPECTRAL_FLOOR)))


@dataclass(frozen=True)
class ProcessedWindow:
    """The original and enhanced PCM cover the same audio sample interval."""
    raw_pcm16: bytes
    filtered_pcm16: bytes
    features: dict


class NoiseProcessor:
    """Causal overlap-add enhancement, with one audio-hop processing latency."""

    def __init__(self, profile, motion_at, *, event_threshold_db=6.0):
        self.profile, self.motion_at = profile, motion_at
        self.dsp = SpectralAnalysis(profile.rate)
        self.threshold = event_threshold_db
        self.origin = None
        self.output_frames = 0
        self._pending = bytearray()
        self._previous = np.zeros(self.dsp.hop)
        self._previous_raw = b""
        self._overlap = np.zeros(self.dsp.hop)

    def feed(self, pcm16, *, first_sample_ns):
        if len(pcm16) % 2:
            raise ValueError("PCM16 audio must contain whole samples")
        if self.origin is None:
            self.origin = first_sample_ns
        self._pending.extend(pcm16)
        size = self.dsp.hop * 2
        while len(self._pending) >= size:
            raw = bytes(self._pending[:size])
            del self._pending[:size]
            result = self._advance(raw)
            if result is not None:
                yield result

    def finish(self):
        if self._pending:
            result = self._advance(bytes(self._pending))
            self._pending.clear()
            if result is not None:
                yield result
        if self._previous_raw:
            result = self._advance(b"")
            if result is not None:
                yield result

    def _advance(self, raw):
        dsp = self.dsp
        current = np.zeros(dsp.hop)
        current[:len(raw)//2] = np.frombuffer(raw, dtype="<i2") / 32768
        spectrum, power = dsp.spectrum(np.concatenate((self._previous, current)))
        frames = len(self._previous_raw) // 2
        timestamp = self.origin + round((self.output_frames + frames) / dsp.rate * 1e9)
        motion = self.motion_at(timestamp)
        estimate = self.profile.estimate(motion)
        gain = np.ones_like(power)
        if estimate is not None:
            # A conservative amplitude floor preserves weak/overlapping cues.
            residual = np.maximum(power - 0.8 * estimate.median, 0.04 * power)
            gain = np.sqrt(residual / np.maximum(power, SPECTRAL_FLOOR))
        frame = np.fft.irfft(spectrum * gain, n=dsp.length) * dsp.window
        filtered = self._overlap + frame[:dsp.hop]
        result = None
        if frames:
            filtered_pcm = np.clip(np.rint(filtered[:frames] * 32768), -32768, 32767).astype("<i2").tobytes()
            features = self._features(power, motion, estimate, filtered[:frames], timestamp, frames)
            features.update(analysis_start_monotonic_ns=features["start_monotonic_ns"],
                            analysis_center_monotonic_ns=timestamp,
                            analysis_end_monotonic_ns=self.origin + round(
                                (self.output_frames + frames + len(raw) // 2) / dsp.rate * 1e9))
            if features["event_candidate"]:
                # Locate the strongest excess-energy sample within the actual
                # analysis window. The output block ends at the window centre.
                high = (dsp.frequency >= 5000) & (dsp.frequency <= 12000)
                peak_signal = frame
                if high.any() and features["high_frequency_excess_db"] > features["excess_db"]:
                    peak_signal = np.fft.irfft(spectrum * gain * high, n=dsp.length) * dsp.window
                peak_offset = int(np.argmax(abs(peak_signal[:frames + len(raw) // 2])))
                peak_frame = self.output_frames + peak_offset
                features["event_peak_frame"] = peak_frame
                peak_ns = self.origin + round(peak_frame / dsp.rate * 1e9)
                features["event_peak_monotonic_ns"] = peak_ns
                peak_motion = self.motion_at(peak_ns)
                features["event_motion"] = motion_context(peak_motion, peak_ns)
                features["event_alignment_status"] = "matched"
                if peak_motion is None:
                    features.update(event_candidate=None, event_alignment_status="no_motion_at_peak")
                elif peak_motion.moving != motion.moving:
                    # A window crossing a motion transition can see the motor
                    # start as excess over the idle profile. Require the
                    # candidate to also exceed the noise expected at its peak.
                    peak_estimate = self.profile.estimate(peak_motion)
                    if peak_estimate is None:
                        features.update(event_candidate=None, event_alignment_status="peak_profile_unmatched")
                    else:
                        peak_excess = db(power.sum()) - db(peak_estimate.upper.sum())
                        if high.any():
                            peak_excess = max(peak_excess, db(power[high].sum()) - db(peak_estimate.upper[high].sum()))
                        features.update(event_alignment_status="motion_transition_rechecked",
                                        event_peak_noise_profile=peak_estimate.kind,
                                        event_peak_excess_db=peak_excess,
                                        event_candidate=peak_excess >= self.threshold)
            result = ProcessedWindow(self._previous_raw, filtered_pcm, features)
            self.output_frames += frames
        self._previous, self._previous_raw = current, raw
        self._overlap = frame[dsp.hop:]
        return result

    def _features(self, power, motion, estimate, filtered, timestamp, frames):
        dsp = self.dsp
        total = float(power.sum())
        high = (dsp.frequency >= 5000) & (dsp.frequency <= 12000)
        features = {"start_frame": self.output_frames, "frames": frames,
                    "start_monotonic_ns": self.origin + round(self.output_frames / dsp.rate * 1e9),
                    "end_monotonic_ns": timestamp, "analysis_window_ms": 40,
                    "raw_rms_dbfs": db(np.mean(self._previous[:frames]**2)),
                    "filtered_rms_dbfs": db(np.mean(filtered**2)),
                    "analysis_rms_dbfs": db(total),
                    "spectral_centroid_hz": float(power @ dsp.frequency / max(total, SPECTRAL_FLOOR)),
                    "high_frequency_energy_percent": float(100 * power[high].sum() / max(total, SPECTRAL_FLOOR)),
                    "noise_profile": "unmatched" if estimate is None else estimate.kind,
                    "event_candidate": None,
                    "analysis_motion": motion_context(motion, timestamp)}
        if estimate is None:
            features["profile_status"] = "telemetry_unavailable" if motion is None else "movement_unmatched"
        else:
            features["profile_status"] = "matched"
        if estimate is not None:
            excess = db(total) - db(estimate.upper.sum())
            features.update(expected_noise_dbfs=db(estimate.median.sum()), excess_db=excess,
                            matched_templates=estimate.matches, match_distance=estimate.distance)
            if high.any():
                high_excess = db(power[high].sum()) - db(estimate.upper[high].sum())
                features["high_frequency_excess_db"] = high_excess
                excess = max(excess, high_excess)
            features["event_candidate"] = excess >= self.threshold
        return features


def motion_context(motion, timestamp):
    """Expose which available motion observation actually supports an audio timestamp."""
    if motion is None:
        return {"state": "unavailable", "timing": "no_recent_observation"}
    context = {"state": "moving" if motion.moving else "idle",
               "timing": "constant_or_unstamped_motion"}
    if motion.observed_monotonic_ns is not None:
        context.update(timing="local_receipt", observed_monotonic_ns=motion.observed_monotonic_ns,
                       observation_age_ms=(timestamp - motion.observed_monotonic_ns) / 1e6,
                       source_unix_nano=motion.source_unix_nano,
                       receive_minus_source_ms=motion.receive_minus_source_ms,
                       relative_receive_delay_ms=motion.relative_receive_delay_ms)
    return context


class NoiseOutput:
    """Write streaming results next to the untouched original recording."""

    def __init__(self, directory, profile, motion_at):
        self.directory = Path(directory)
        self.processor = NoiseProcessor(profile, motion_at)
        self.counts = Counter()
        self.status_counts = Counter()
        self.candidate_count = 0
        self._finished = False

    def __enter__(self):
        self.wav = wave.open(str(self.directory / "audio_filtered.wav"), "wb")
        try:
            self.wav.setparams((1, 2, self.processor.dsp.rate, 0, "NONE", "not compressed"))
            self.log = (self.directory / "audio_features.jsonl").open("w", buffering=1, encoding="utf-8")
        except BaseException:
            self.wav.close()
            raise
        return self

    def _write(self, windows):
        for window in windows:
            self.wav.writeframesraw(window.filtered_pcm16)
            self.log.write(json.dumps(window.features, allow_nan=False) + "\n")
            self.counts[window.features["noise_profile"]] += 1
            self.status_counts[window.features["profile_status"]] += 1
            self.candidate_count += window.features["event_candidate"] is True

    def feed(self, pcm16, first_sample_ns):
        self._write(self.processor.feed(pcm16, first_sample_ns=first_sample_ns))

    def __exit__(self, *_):
        try:
            if not self._finished:
                self._write(self.processor.finish())
                self._finished = True
        finally:
            self.wav.close()
            self.log.close()
        (self.directory / "noise_summary.json").write_text(json.dumps({
            "processed_frames": self.processor.output_frames, "windows_by_profile": dict(self.counts),
            "windows_by_status": dict(self.status_counts), "candidate_windows": self.candidate_count,
        }, indent=2) + "\n", encoding="utf-8")


def analyze_recording(directory, profile, out):
    directory, out = Path(directory), Path(out)
    metadata, pcm = read_recording(directory)
    profile.check_input(metadata["sample_rate"], metadata.get("microphone"), metadata.get("pulse_source"))
    history = MotionHistory.from_recording(directory, profile.arm) if metadata.get("robot_id") else None
    out.mkdir(parents=True, exist_ok=False)
    with NoiseOutput(out, profile, history.at if history else lambda _: IDLE) as output:
        for i in range(0, len(pcm), 8192):
            output.feed(pcm[i:i+8192], metadata["audio_first_adc_monotonic_ns"])
    if output.processor.output_frames != metadata["frames"]:
        raise RuntimeError("Enhanced audio length differs from the original recording")
