import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from noise_calibration import (
    IDLE, Motion, MotionHistory, NoiseProcessor, NoiseProfile,
    analyze_recording, calibration_profile,
)


RATE = 48_000
HOP = 960
ORIGIN = 10_000_000_000


def pcm(samples):
    return np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2").tobytes()


def record_fixture(directory, samples, *, moving=False, velocity=0.2):
    """Write the same local recording contract as audio_sync.record."""
    directory.mkdir()
    with wave.open(str(directory / "audio.wav"), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm(samples))
    metadata = {"status": "complete", "frames": len(samples), "sample_rate": RATE,
                "microphone": "fake", "pulse_source": None,
                "robot_id": "simulator" if moving else None,
                "audio_first_adc_monotonic_ns": ORIGIN, "dropped_audio_blocks": 0}
    (directory / "metadata.json").write_text(json.dumps(metadata))
    with (directory / "audio_blocks.jsonl").open("w") as blocks, \
            (directory / "robot_events.jsonl").open("w") as events:
        for i in range(0, len(samples), HOP):
            timestamp = ORIGIN + round(i / RATE * 1e9)
            blocks.write(json.dumps({"start_frame": i, "frames": min(HOP, len(samples) - i), "status": ""}) + "\n")
            if moving:
                state = {"arm": "arm", "mode": "moving", "sampled_unix_nano": "100",
                         "measured_joints": [0., -1., 1., 0., 0.],
                         "measured_joint_velocities": [velocity, 0., 0., 0., 0.],
                         "gripper_opening": .5, "fault": None}
                events.write(json.dumps({"local_monotonic_ns": timestamp, "event": "server",
                                         "payload": {"kind": "state", "state": {"arms": [state]}}}) + "\n")


def read_audio(path):
    with wave.open(str(path), "rb") as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(float) / 32768


def tone_amplitude(samples, frequency):
    t = np.arange(len(samples)) / RATE
    return abs(np.dot(samples * np.hanning(len(samples)), np.exp(-2j * np.pi * frequency * t)))


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(RATE * 2) / RATE
        self.room = .018 * np.sin(2 * np.pi * 200 * self.t)
        self.motor = .07 * np.sin(2 * np.pi * 900 * self.t)

    def test_motion_conditioned_calibration_and_enhancement(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            record_fixture(base / "idle", self.room)
            record_fixture(base / "motion", self.room + self.motor, moving=True)
            profile = calibration_profile([base / "idle"], [base / "motion"])
            profile.save(base / "profile.npz")
            profile = NoiseProfile.load(base / "profile.npz")
            self.assertEqual(profile.arm, "arm")
            self.assertEqual(profile.estimate(IDLE).kind, "idle")

            # A held-out synthetic contact tone is outside the calibrated motor band.
            task = .045 * np.sin(2 * np.pi * 6000 * self.t)
            task[(self.t < .7) | (self.t >= 1.3)] = 0
            raw = self.room + self.motor + task
            record_fixture(base / "trial", raw, moving=True)
            analyze_recording(base / "trial", profile, base / "enhanced")
            reduced = read_audio(base / "enhanced/audio_filtered.wav")
            self.assertEqual(len(reduced), len(raw))
            self.assertLess(tone_amplitude(reduced[:RATE//2], 900),
                            tone_amplitude(raw[:RATE//2], 900) * .65)
            interval = slice(round(.8 * RATE), round(1.2 * RATE))
            self.assertGreater(tone_amplitude(reduced[interval], 6000),
                               tone_amplitude(raw[interval], 6000) * .9)

            rows = [json.loads(line) for line in (base / "enhanced/audio_features.jsonl").read_text().splitlines()]
            self.assertEqual(sum(row["frames"] for row in rows), len(raw))
            self.assertTrue(all(row["noise_profile"] == "movement" for row in rows))
            inside = [row for row in rows if .8 < row["start_frame"] / RATE < 1.2]
            outside = [row for row in rows if .2 < row["start_frame"] / RATE < .5]
            self.assertTrue(all(row["event_candidate"] for row in inside))
            self.assertTrue(all(not row["event_candidate"] for row in outside))

    def test_unknown_motion_passes_audio_and_preserves_partial_block(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            record_fixture(base / "idle", self.room)
            record_fixture(base / "motion", self.room + self.motor, moving=True)
            profile = calibration_profile([base / "idle"], [base / "motion"])
            unknown = Motion(True, (100.,) * 11)
            self.assertIsNone(profile.estimate(unknown))
            processor = NoiseProcessor(profile, lambda _: unknown)
            samples = pcm((self.room + self.motor)[:HOP * 2 + 101])
            processed = []
            for start in range(0, len(samples), 766):
                processed.extend(processor.feed(samples[start:start + 766], first_sample_ns=ORIGIN))
            processed.extend(processor.finish())
            self.assertEqual(b"".join(w.raw_pcm16 for w in processed), samples)
            self.assertEqual(b"".join(w.filtered_pcm16 for w in processed), samples)
            self.assertTrue(all(w.features["event_candidate"] is None for w in processed))

    def test_motion_freshness_and_reconnect(self):
        history = MotionHistory("arm")
        state = {"kind": "state", "state": {"arms": [{"arm": "arm", "sampled_unix_nano": "1",
                 "measured_joints": [0.] * 5, "measured_joint_velocities": [0.4] * 5,
                 "mode": "moving"}]}}
        history.observe(ORIGIN, "snapshot", state)
        self.assertIsNone(history.at(ORIGIN))
        history.observe(ORIGIN, "server", state)
        self.assertTrue(history.at(ORIGIN + 20_000_000).moving)
        self.assertIsNone(history.at(ORIGIN + 260_000_000))
        history.observe(ORIGIN + 30_000_000, "stream_error", {})
        self.assertIsNone(history.at(ORIGIN + 40_000_000))

    def test_delayed_source_feedback_does_not_become_fresh_on_receipt(self):
        history = MotionHistory("arm")
        arm = {"arm": "arm", "sampled_unix_nano": "1000000000", "measured_joints": [0.] * 5,
               "measured_joint_velocities": [0.4] * 5, "mode": "moving"}
        state = {"kind": "state", "state": {"arms": [arm]}}
        history.observe(ORIGIN, "server", state, received_unix_ns=1_010_000_000)
        self.assertTrue(history.at(ORIGIN).moving)
        # A delayed copy received 300 ms later is still the old source sample.
        history.observe(ORIGIN + 300_000_000, "server", state, received_unix_ns=1_310_000_000)
        self.assertIsNone(history.at(ORIGIN + 300_000_000))

    def test_acoustic_peak_and_motion_use_the_same_sample_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            record_fixture(base / "idle", self.room)
            record_fixture(base / "motion", self.room + self.motor, moving=True)
            profile = calibration_profile([base / "idle"], [base / "motion"])
            # Place a click shortly after a 20 ms hop boundary. Its detection
            # window starts earlier, so the window centre is not the click time.
            peak_frame = 3 * HOP + 145
            signal = self.room[:5 * HOP].copy()
            signal[peak_frame] += .7
            peak_ns = ORIGIN + round(peak_frame / RATE * 1e9)
            moving = Motion(True, tuple(profile.motion_vectors[0]), peak_ns - 2_000_000)
            processor = NoiseProcessor(profile, lambda t: moving if t >= peak_ns - 2_000_000 else IDLE)
            windows = []
            for start in range(0, len(signal), HOP):
                windows.extend(processor.feed(pcm(signal[start:start + HOP]),
                                              first_sample_ns=ORIGIN + round(start / RATE * 1e9)))
            candidates = [window.features for window in windows if window.features["event_candidate"]]
            self.assertTrue(candidates)
            event = candidates[0]
            self.assertLessEqual(abs(event["event_peak_frame"] - peak_frame), 2)
            self.assertLessEqual(abs(event["event_peak_monotonic_ns"] - peak_ns), 2 * 1e9 / RATE)
            self.assertLess(event["analysis_center_monotonic_ns"], event["event_peak_monotonic_ns"])
            self.assertLess(event["event_peak_monotonic_ns"], event["analysis_end_monotonic_ns"])
            self.assertEqual(event["analysis_motion"]["state"], "idle")
            self.assertEqual(event["event_motion"]["state"], "moving")
            self.assertAlmostEqual(event["event_motion"]["observation_age_ms"], 2, delta=.05)

    def test_rejects_movement_without_telemetry_and_different_input(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            record_fixture(base / "idle", self.room)
            record_fixture(base / "bad", self.motor)
            with self.assertRaisesRegex(ValueError, "requires RUA telemetry"):
                calibration_profile([base / "idle"], [base / "bad"])
            record_fixture(base / "motion", self.room + self.motor, moving=True)
            profile = calibration_profile([base / "idle"], [base / "motion"])
            with self.assertRaisesRegex(ValueError, "different input"):
                profile.check_input(RATE, "another microphone", None)


if __name__ == "__main__":
    unittest.main()
