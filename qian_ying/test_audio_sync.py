import io
import json
from pathlib import Path
import queue
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audio_sync import Clock, ContinuousMicrophone, RobotTelemetry, sse_messages


class CaptureTests(unittest.TestCase):
    def test_adc_timestamp_uses_portaudio_clock_difference(self):
        mic = ContinuousMicrophone.__new__(ContinuousMicrophone)
        mic.rate = 48_000
        mic._queue = queue.Queue()
        mic.dropped_blocks = 0
        timing = SimpleNamespace(currentTime=5.0, inputBufferAdcTime=4.97)
        pcm = b"\x01\x02" * 960
        with patch("audio_sync.time.monotonic_ns", return_value=1_000_000_000):
            mic._callback(pcm, 960, timing, "")
        block = mic.read()
        self.assertEqual(block.pcm16, pcm)
        self.assertEqual(block.frames, 960)
        self.assertEqual(block.timestamp_source, "portaudio_adc")
        self.assertEqual(block.adc_start_ns, 970_000_000)

    def test_shared_clock(self):
        clock = Clock(100_000_000, 20_000_000_000)
        stamp = clock.stamp(125_000_000)
        self.assertEqual(stamp["recording_time_s"], 0.025)
        self.assertEqual(stamp["local_unix_nano"], "20025000000")

    def test_inconsistent_driver_time_falls_back_to_callback(self):
        mic = ContinuousMicrophone.__new__(ContinuousMicrophone)
        mic.rate = 48_000
        mic._queue = queue.Queue()
        mic.dropped_blocks = 0
        timing = SimpleNamespace(currentTime=5.0, inputBufferAdcTime=4.99)
        with patch("audio_sync.time.monotonic_ns", return_value=1_000_000_000):
            mic._callback(b"\x00\x00" * 960, 960, timing, "")
        block = mic.read()
        self.assertEqual(block.timestamp_source, "callback_estimate")
        self.assertEqual(block.adc_start_ns, 980_000_000)
        self.assertEqual(block.reported_portaudio_start_ns, 990_000_000)

    def test_stream_reads_robot_state_and_job_updates(self):
        state = {"kind": "state", "state": {"arms": [{"arm": "arm", "mode": "moving",
                                                        "sampled_unix_nano": "20"}]}}
        job = {"kind": "job_run_state", "job_run": {"id": "job-1", "phase": {"kind": "completed"}}}
        stream = (f"event: snapshot\nid: instance:1\ndata: {json.dumps({'items': [state]})}\n\n"
                  f"event: server\nid: instance:2\ndata: {json.dumps(job)}\n\n").encode()
        parsed = list(sse_messages(io.BytesIO(stream)))
        self.assertEqual(parsed[1][0:2], ("server", "instance:2"))

        class Reader:
            def events(self, robot, cursor):
                return io.BytesIO(stream)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            telemetry = RobotTelemetry(Reader(), "robot-1", Clock.now(), path)
            telemetry.start()
            try:
                self.assertTrue(telemetry.ready.wait(timeout=1))
                deadline = time.monotonic() + 1
                while telemetry.events_written < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
            finally:
                telemetry.close()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[0]["payload"], state)
            self.assertEqual(rows[1]["payload"], job)
            self.assertEqual(rows[1]["robot_id"], "robot-1")
            self.assertGreaterEqual(rows[1]["local_monotonic_ns"], rows[0]["local_monotonic_ns"])


if __name__ == "__main__":
    unittest.main()
