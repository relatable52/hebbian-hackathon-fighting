"""No robot or running server needed."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from controller.observations import CubeState, Observer


class FeedbackTests(unittest.IsolatedAsyncioTestCase):
    def test_contacts_are_current_and_distinct(self) -> None:
        fixed = {"finger": "arm_fixed_finger", "piece": "nX_pZ", "normal_newtons": 0.3}
        moving = {
            "finger": "arm_moving_finger",
            "piece": "pX_pZ",
            "normal_newtons": 0.4,
        }
        sample = {
            "timestamp": 1,
            "simulation_seconds": 1,
            "fixture": [0.22, 0, 0],
            "position_m": [0.22, 0, 0.0305],
            "quaternion_wxyz": [1, 0, 0, 0],
            "lower_yaw_deg": 0,
            "turn": [0, 0],
            "shift": 0,
            "lower": 0,
            "warnings": 0,
            "unwanted": False,
            "fixture_hit": False,
            "supported": True,
            "touched": [fixed["finger"], moving["finger"]],
        }
        for contacts, expected in [
            ([], False),
            ([fixed, fixed], False),
            ([fixed, {**moving, "piece": "pX_nZ"}], False),
            ([fixed, moving], True),
        ]:
            state = CubeState.model_validate({**sample, "contacts": contacts})
            self.assertEqual(state.top_grasp, expected)

    def test_partial_turn_is_the_no_turn_reference(self) -> None:
        from controller.grasp import check_cube

        cube = CubeState.model_construct(
            turn=(44.8, 45.2), warnings=0, unwanted=False, lower=0.1, shift=0.2
        )
        obs = SimpleNamespace(cube=cube)
        self.assertAlmostEqual(cube.relative_angle, 45)
        check_cube(obs, cube.relative_angle)
        with self.assertRaises(RuntimeError):
            check_cube(obs, 0)
        cube.turn = (40.0, 46.0)
        with self.assertRaises(RuntimeError):
            _ = cube.relative_angle

    async def test_old_simulator_format_is_rejected(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "cube-state.json").write_text(json.dumps({"timestamp": 0}))
            arm = SimpleNamespace(state=AsyncMock())
            with self.assertRaisesRegex(RuntimeError, "Restart just sim"):
                await Observer(arm, path).read()

    async def test_begin_skill_waits_for_matching_feedback(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            observer = Observer(AsyncMock(), path)
            previous = SimpleNamespace(cube=SimpleNamespace(skill_id="previous"))
            current = SimpleNamespace(cube=SimpleNamespace(skill_id="new"))
            observer.read = AsyncMock(side_effect=[previous, current])
            with patch(
                "controller.observations.uuid.uuid4",
                return_value=SimpleNamespace(hex="new"),
            ):
                obs = await observer.begin_skill()
            self.assertEqual((path / "skill-request").read_text(), "new")
            self.assertIs(obs, current)
            self.assertEqual(observer.skill_id, "new")
