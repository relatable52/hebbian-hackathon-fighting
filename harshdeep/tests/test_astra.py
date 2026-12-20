import base64
import json
import unittest
from unittest.mock import Mock

from acoustic_robotics.astra import AstraAgent, AstraAPIError, AstraClient, MODEL
from acoustic_robotics.audio import SyntheticAudio
from acoustic_robotics.contracts import Action, Mode, Observation, Phase


class AstraTests(unittest.TestCase):
    def test_native_audio_and_fresh_audio_only_payload(self):
        audio = SyntheticAudio(sample_rate=48000, duration_s=.03).capture(Phase.READY)
        agent = AstraAgent(Mock(), visual_context="calibration example")
        visual = agent.payload(Observation(Phase.READY, Mode.AV, audio, (b"\xff\xd8\xffimage",)))
        parts = visual["input"][0]["content"]
        self.assertEqual([part["type"] for part in parts], ["input_text", "input_audio", "input_image"])
        self.assertEqual(base64.b64decode(parts[1]["audio_url"].split(",", 1)[1]), audio.pcm16)
        self.assertEqual(parts[1]["format"]["sample_rate"], 48000)
        self.assertIn("calibration example", parts[0]["text"])
        agent.reset(Mode.AUDIO)
        blind = agent.payload(Observation(Phase.LISTEN, Mode.AUDIO, audio, previous_action=Action.HANDOFF))
        self.assertEqual([part["type"] for part in blind["input"][0]["content"]], ["input_text", "input_audio"])
        self.assertNotIn("calibration example", json.dumps(blind))
        self.assertNotIn("previous_response_id", blind)
        self.assertFalse(blind["store"])
        self.assertEqual(blind["model"], MODEL)

    def test_response_is_a_real_proposal_and_refusal_stops(self):
        client = AstraClient("test-key")
        decision = {"action": "move_cartesian", "target": {"frame": "base_link", "xyz_m": [0.2, 0, 0.15], "rpy_deg": None},
                    "confidence": "high", "rationale": "Synthetic goal"}
        client.request = Mock(return_value={"status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(decision)}]}]})
        result = client.respond({})
        self.assertFalse(result.simulated)
        self.assertEqual(result.target.xyz_m, (.2, 0, .15))
        client.request.return_value = {"status": "completed", "output": [
            {"type": "message", "content": [{"type": "refusal", "refusal": "cannot determine"}]}]}
        with self.assertRaises(AstraAPIError):
            client.respond({})
