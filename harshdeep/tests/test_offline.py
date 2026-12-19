import json
import tempfile
import unittest
from pathlib import Path

from acoustic_robotics.agent import MockAgent
from acoustic_robotics.audio import PCMBuffer, ReplayAudio, SyntheticAudio, read_wav, wav_bytes
from acoustic_robotics.contracts import Action, Decision, Mode, Observation, Phase
from acoustic_robotics.controller import Controller, ObservationManager
from acoustic_robotics.robot import MockRobot, RuaBackend
from acoustic_robotics.safety import SafetyError, SafetyGate
from acoustic_robotics.trace import Trace


class OfflineTests(unittest.TestCase):
    def controller(self, scenario="success", **kwargs):
        robot = MockRobot()
        agent = MockAgent(scenario)
        trace = Trace(scenario)
        manager = ObservationManager(SyntheticAudio(duration_s=.03))
        return Controller(agent, robot, manager, trace, **kwargs)

    def test_success(self):
        c = self.controller()
        self.assertIs(c.run(), Phase.COMPLETE)
        self.assertEqual(c.agent.session, 2)
        phases = [e["phase"] for e in c.trace.events if e["kind"] == "model"]
        self.assertEqual(phases, ["pickup", "approach", "handoff", "listen", "reassess", "verify"])
        payload = c.trace.payload(c.phase)
        self.assertTrue(payload["simulation"])
        self.assertIsNone(payload["physical_success"])
        self.assertTrue(any(e.get("independent_mock") for e in payload["events"]))

    def test_uncertain_stops(self):
        c = self.controller("uncertain")
        self.assertIs(c.run(), Phase.ABORTED)
        self.assertTrue(c.robot.stopped)
        self.assertFalse(any(e.get("independent_mock") for e in c.trace.events))

    def test_failed_independent_verification(self):
        c = self.controller()
        c.robot.verification_passes = False
        self.assertIs(c.run(), Phase.ABORTED)
        self.assertTrue(c.robot.stopped)

    def test_camera_detached(self):
        c = self.controller()
        calls = []
        c.observations.camera = lambda: calls.append("frame") or (b"fake",)
        c.run()
        self.assertEqual(len(calls), 3)  # READY, PICKUP, APPROACH only
        self.assertIsNone(c.observations.camera)
        audio_only = [e for e in c.trace.events if e.get("mode") == "audio_only" and e["kind"] == "audio"]
        self.assertTrue(audio_only)
        self.assertTrue(all(e["image_count"] == 0 for e in audio_only))

    def test_observation_rejects_image_leakage(self):
        sound = SyntheticAudio(duration_s=.03).capture(Phase.LISTEN)
        with self.assertRaises(ValueError):
            Observation(Phase.LISTEN, Mode.AUDIO, sound, (b"image",))

    def test_action_allowlist(self):
        audio = SyntheticAudio(duration_s=.03).capture(Phase.READY)
        obs = Observation(Phase.READY, Mode.AV, audio)
        with self.assertRaises(SafetyError):
            SafetyGate().validate(Decision(Action.VERIFY, "bogus", "low"), obs, simulated=True)

    def test_action_budget(self):
        c = self.controller(max_actions=2)
        self.assertIs(c.run(), Phase.ABORTED)
        self.assertTrue(c.robot.stopped)
        self.assertEqual(c.trace.events[-1]["aborted_from"], "approach")
        self.assertEqual(c.trace.events[-1]["stage"], 2)

    def test_hardware_disabled(self):
        with self.assertRaises(NotImplementedError):
            RuaBackend()
        c = self.controller()
        c.robot.simulated = False
        self.assertIs(c.step(), Phase.ABORTED)
        self.assertEqual(c.robot.history, [])

    def test_wav_roundtrip(self):
        source = SyntheticAudio(duration_s=.03)
        audio = source.capture(Phase.LISTEN)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"label_hidden.wav"
            path.write_bytes(wav_bytes(audio))
            loaded = read_wav(path)
            self.assertEqual(loaded.pcm16, audio.pcm16)
            self.assertEqual(loaded.sample_rate, 48000)
            replay = ReplayAudio([path]).capture(Phase.LISTEN)
            self.assertEqual(replay.source, "replay")

    def test_ring_eviction(self):
        buf = PCMBuffer(8000, .002)  # capacity 16 samples
        buf.append(b"\x01\x00"*12, 0)
        buf.append(b"\x02\x00"*12, 1_500_000)
        window = buf.latest(.002)
        self.assertEqual(window.pcm16, b"\x01\x00"*4+b"\x02\x00"*12)
        self.assertEqual(window.start_monotonic_ns, 1_000_000)
        self.assertAlmostEqual(window.duration_s,.002)

    def test_trace_writes(self):
        c = self.controller()
        c.run()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"trace.json"
            c.trace.write(out,c.phase)
            value=json.loads(out.read_text())
            self.assertEqual(value["source"], "python_offline_controller")
            self.assertNotIn("pcm16", out.read_text())


if __name__ == "__main__":
    unittest.main()
