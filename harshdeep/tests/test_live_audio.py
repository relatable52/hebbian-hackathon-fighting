import json
import struct
import tempfile
import time
import unittest
import wave
from pathlib import Path

from acoustic_robotics.contracts import Phase
from acoustic_robotics.live_audio import LiveAudioSession
from qian_ying.audio_sync import AudioBlock


class FakeMicrophone:
    rate = 8000
    device = "fake microphone"
    dropped_blocks = 0

    def __init__(self):
        self.index = 0

    def __enter__(self):
        self.start = time.monotonic_ns()
        return self

    def __exit__(self, *exc):
        pass

    def read(self, timeout):
        time.sleep(.02)
        self.index += 1
        start = self.start + (self.index - 1) * 20_000_000
        return AudioBlock(struct.pack("<h", self.index) * 160, 160, start,
                          time.monotonic_ns(), "fake_adc", "")

    def remaining(self):
        return iter(())


class FakeRuaReader:
    def events(self, robot, cursor):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def __iter__(self):
        payload = {"kind": "state", "state": {"arms": []}}
        for index in range(100):
            yield b"event: server\n"
            yield f"id: test:{index}\n".encode()
            yield f"data: {json.dumps(payload)}\n".encode()
            yield b"\n"
            time.sleep(.01)


class LiveAudioTests(unittest.TestCase):
    def test_fresh_observations_match_continuous_wav_and_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "capture"
            with LiveAudioSession(out, rate=8000, window_s=.06, microphone=FakeMicrophone(),
                                  reader=FakeRuaReader(), robot="test-robot") as session:
                first = session.capture(Phase.READY)
                # Mimic a slow decision: background consumer must keep writing.
                time.sleep(.16)
                second = session.capture(Phase.LISTEN)
            metadata = json.loads((out / "metadata.json").read_text())
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["dropped_audio_blocks"], 0)
            self.assertGreater(metadata["robot_events"], 0)
            rows = [json.loads(line) for line in (out / "observation_windows.jsonl").read_text().splitlines()]
            self.assertGreater(rows[1]["start_frame"], rows[0]["end_frame"])
            with wave.open(str(out / "audio.wav"), "rb") as wav:
                self.assertEqual(wav.getnframes(), metadata["frames"])
                for audio, row in zip((first, second), rows):
                    wav.setpos(row["start_frame"])
                    self.assertEqual(wav.readframes(480), audio.pcm16)
                    self.assertEqual(audio.start_monotonic_ns, row["start_monotonic_ns"])
            events = [json.loads(line) for line in (out / "robot_events.jsonl").read_text().splitlines()]
            self.assertEqual(events[0]["robot_id"], "test-robot")
            self.assertGreaterEqual(events[0]["recording_time_s"], 0)

    def test_audio_status_marks_recording_partial(self):
        mic = FakeMicrophone()
        original = mic.read

        def faulty(timeout):
            block = original(timeout)
            return AudioBlock(block.pcm16, block.frames, block.adc_start_ns, block.callback_ns, "fake_adc", "input overflow")

        mic.read = faulty
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "capture"
            with self.assertRaises(RuntimeError):
                with LiveAudioSession(out, rate=8000, microphone=mic):
                    pass
            self.assertEqual(json.loads((out / "metadata.json").read_text())["status"], "partial")
