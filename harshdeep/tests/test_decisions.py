import unittest

from acoustic_robotics.agent import DecisionReplayAgent
from acoustic_robotics.audio import SyntheticAudio
from acoustic_robotics.contracts import Action, Decision, Phase
from acoustic_robotics.controller import Controller, ObservationManager
from acoustic_robotics.robot import MockRobot
from acoustic_robotics.trace import Trace


def response(action, **fields):
    return {"action": action, "rationale": "Offline example", "confidence": "high", **fields}


def move(**fields):
    return response("move_cartesian", target={"frame": "base_link", "xyz_m": [0.2, 0, 0.15]}, **fields)


class DecisionTests(unittest.TestCase):
    def controller(self, decisions):
        camera_calls = []
        camera = lambda: camera_calls.append(1) or (b"frame",)
        runner = Controller(DecisionReplayAgent(decisions), MockRobot(),
                            ObservationManager(SyntheticAudio(duration_s=.03), camera), Trace("replay"))
        return runner, camera_calls

    def test_coordinates_reach_backend_with_fresh_observations(self):
        decisions = [move(), response("close_gripper"), response("pickup_designated_key"),
                     response("approach_fixture"), response("handoff_audio_only"),
                     response("observe_audio"), move(), response("reassess"),
                     response("verify_independently")]
        runner, camera_calls = self.controller(decisions)
        self.assertIs(runner.run(), Phase.COMPLETE)
        self.assertEqual(runner.robot.history.count(Action.MOVE), 2)
        self.assertEqual([target.xyz_m for target in runner.robot.targets], [(0.2, 0, 0.15)] * 2)
        self.assertEqual(len(camera_calls), 5)
        observations = [e for e in runner.trace.events if e["kind"] == "audio"]
        self.assertEqual(len(observations), len(decisions))
        self.assertTrue(all(e["image_count"] == 0 for e in observations[5:]))
        moves = [e for e in runner.trace.events if e["kind"] == "model" and e["title"] == "move_cartesian"]
        self.assertEqual(moves[1]["target"]["frame"], "base_link")
        self.assertEqual(moves[1]["target"]["xyz_m"], (0.2, 0, 0.15))

    def test_invalid_model_output_stops_before_execution(self):
        valid = move()
        invalid = [dict(valid, target=None), dict(valid, simulated=False),
                   dict(valid, target={"frame": "camera", "xyz_m": [0.2, 0, 0.15]}),
                   dict(valid, target={"frame": "base_link", "xyz_m": [0.2, True, 0.15]}),
                   dict(valid, target={"frame": "base_link", "xyz_m": [float("nan"), 0, 0.15]}),
                   dict(valid, target={"frame": "base_link", "xyz_m": [0.2, 0]}),
                   dict(valid, action="open_gripper"), dict(valid, confidence="low")]
        for payload in invalid:
            with self.subTest(payload=payload):
                runner, _ = self.controller([payload])
                self.assertIs(runner.run(), Phase.ABORTED)
                self.assertEqual(runner.robot.history, [])
                self.assertTrue(runner.robot.stopped)

    def test_parser_preserves_orientation_and_caller_mode(self):
        payload = move()
        payload["target"]["rpy_deg"] = [180, 0, 90]
        decision = Decision.from_payload(payload, simulated=False)
        self.assertEqual(decision.target.rpy_deg, (180, 0, 90))
        self.assertFalse(decision.simulated)
