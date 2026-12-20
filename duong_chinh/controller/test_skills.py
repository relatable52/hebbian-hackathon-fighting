"""Exercise feedback decisions with synthetic measurements and no RUA server."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from hebbian_rua.client.contract.server_api import ArmMode

from .body import body_cycle, verify_reseat
from .flex import face_error
from .observations import Contact, CubeState
from .turn import quarter_target, remaining, turn


def sample(angle: float, fixed_piece: str = "nX_pZ") -> SimpleNamespace:
    cube = CubeState.model_construct(
        turn=(angle, angle),
        lower_yaw_deg=0,
        quaternion_wxyz=(1, 0, 0, 0),
        warnings=0,
        unwanted=False,
        shift=0.2,
        lower=0.1,
        contacts=[
            Contact(finger="arm_fixed_finger", piece=fixed_piece, normal_newtons=1),
            Contact(finger="arm_moving_finger", piece="pX_pZ", normal_newtons=1),
        ],
    )
    return SimpleNamespace(cube=cube)


class SkillTests(unittest.IsolatedAsyncioTestCase):
    def test_absolute_angles(self) -> None:
        self.assertEqual(remaining(sample(45), 90), 45)
        self.assertEqual(remaining(sample(-45), -90), -45)
        self.assertEqual(remaining(sample(40), 0), -40)
        with self.assertRaises(RuntimeError):
            remaining(sample(-45), 90)

    def test_body_requires_contact_below_seam(self) -> None:
        self.assertFalse(sample(0).cube.body_grasp)
        body = sample(0, "nX").cube
        self.assertTrue(body.body_grasp)
        body.contacts.pop()
        self.assertFalse(body.body_grasp)

    async def test_correction_uses_measured_shortfall(self) -> None:
        motion = AsyncMock()
        motion.execute.side_effect = [
            SimpleNamespace(observation=sample(x)) for x in (83, 89)
        ]
        with patch(
            "controller.turn.top_layer",
            side_effect=lambda yaw: SimpleNamespace(grasp=(yaw, 0.0, 0.0, 0.0, 0.0)),
        ):
            await turn(motion, sample(45), 90)
        self.assertEqual(motion.execute.await_count, 2)
        self.assertEqual(motion.execute.await_args.args[2][0], 97)

    async def test_refuses_correction_after_contact_loss(self) -> None:
        motion = AsyncMock()
        lost = sample(82)
        lost.cube.contacts.clear()
        motion.execute.return_value = SimpleNamespace(observation=lost)
        with (
            patch(
                "controller.turn.top_layer",
                return_value=SimpleNamespace(grasp=(0.0,) * 5),
            ),
            self.assertRaises(RuntimeError),
        ):
            await turn(motion, sample(45), 90)
        self.assertEqual(motion.execute.await_count, 1)

    async def test_refuses_lift_from_other_grasp_direction(self) -> None:
        obs = sample(0, "nX")
        obs.cube.supported = True
        obs.cube.fixture_hit = False
        obs.arm = SimpleNamespace(
            mode=ArmMode.holding,
            fault=None,
            active_trip=None,
            interlocks=[],
            measured_joints=(0.0,) * 5,
        )
        motion = AsyncMock()
        motion.observe.read.return_value = obs
        plan = SimpleNamespace(approach=(1.0,) * 5, grasp=(1.5,) * 5)
        with (
            patch(
                "controller.body.whole_cube", return_value=(plan, (1.6,) * 5)
            ) as solve,
            self.assertRaisesRegex(RuntimeError, "Body grasp unconfirmed"),
        ):
            await body_cycle(motion, "check-body", "y")
        solve.assert_called_once_with("y")
        motion.move.assert_not_awaited()

    def test_reseat_requires_clear_fingers_and_centered_cube(self) -> None:
        obs = sample(0, "nX")
        obs.cube.fixture = (0.22, 0, 0)
        obs.cube.position_m = (0.22, 0, 0.0305)
        obs.cube.supported = True
        obs.cube.fixture_hit = False
        with self.assertRaisesRegex(RuntimeError, "finger contacts"):
            verify_reseat(obs)
        obs.cube.contacts.clear()
        verify_reseat(obs)
        obs.cube.quaternion_wxyz = (0.999, 0.045, 0, 0)
        with self.assertRaisesRegex(RuntimeError, "tilt"):
            verify_reseat(obs)
        obs.cube.position_m = (0.22, 0, 0.044)
        with self.assertRaisesRegex(RuntimeError, "center error"):
            verify_reseat(obs)

    def test_spin_reseat_checks_actual_target_and_relative_turn(self) -> None:
        obs = sample(0)
        obs.cube.fixture = (0.22, 0, 0)
        obs.cube.position_m = (0.22, 0, 0.0305)
        obs.cube.supported = True
        obs.cube.fixture_hit = False
        obs.cube.contacts.clear()
        obs.cube.lower = 91
        for target in (90, -90):
            obs.cube.lower_yaw_deg = target + 1
            verify_reseat(obs, target)
            with self.assertRaises(RuntimeError):
                verify_reseat(obs, -target)
        obs.cube.turn = (5, 5)
        with self.assertRaises(RuntimeError):
            verify_reseat(obs, -90)

    def test_side_face_angles_after_spin_then_flex(self) -> None:
        half = 0.5**0.5
        # World -Y quarter-turn after yaw 0, +90 or -90 degrees.
        for yaw, quaternion in [
            (0, (half, 0, -half, 0)),
            (90, (0.5, -0.5, -0.5, 0.5)),
            (-90, (0.5, 0.5, -0.5, -0.5)),
        ]:
            self.assertAlmostEqual(face_error(quaternion, yaw), 0)
            self.assertAlmostEqual(face_error((1, 0, 0, 0), yaw), 90)
            if yaw:
                self.assertAlmostEqual(face_error(quaternion, -yaw), 180)

    def test_clockwise_seat_and_rim_catch(self) -> None:
        # Rounded fixture trials after a Y grasp and clockwise spin.
        obs = sample(1.1)
        cube = obs.cube
        cube.contacts.clear()
        cube.fixture = (0.22, 0, 0)
        cube.fixture_hit = False
        cube.supported = True
        cube.lower = 90.5
        cube.lower_yaw_deg = -89.79
        cube.piece_error_deg = 0.65
        cube.position_m = (0.220222, -0.000185, 0.030498)
        cube.quaternion_wxyz = (0.71053, 0, 0, -0.703667)
        verify_reseat(obs, -90)
        cube.piece_error_deg = 3
        with self.assertRaisesRegex(RuntimeError, "piece error"):
            verify_reseat(obs, -90)
        cube.piece_error_deg = 1.18
        cube.lower_yaw_deg = -89.51
        cube.position_m = (0.22519, 0.00032, 0.04181)
        cube.quaternion_wxyz = (0.7035, -0.1089, 0.0984, -0.6958)
        with self.assertRaisesRegex(RuntimeError, "center error"):
            verify_reseat(obs, -90)

    def test_relative_quarters(self):
        for start, expected in [(0, 90), (88.7, 180), (-91, 0), (269, 360)]:
            self.assertEqual(quarter_target(start, "turn-ccw"), expected)
            self.assertEqual(quarter_target(start, "turn-cw"), expected - 180)
            self.assertAlmostEqual(
                remaining(sample(start), expected, relative=True), expected - start
            )
        with self.assertRaises(RuntimeError):
            quarter_target(45, "turn-cw")
        with self.assertRaises(RuntimeError):
            remaining(sample(0), 180, relative=True)

    async def test_second_turn_uses_equivalent_wrist_angle(self):
        motion = AsyncMock()
        motion.execute.return_value = SimpleNamespace(observation=sample(179))
        with patch(
            "controller.turn.top_layer",
            side_effect=lambda yaw: SimpleNamespace(grasp=(yaw, 0, 0, 0, 0)),
        ):
            await turn(motion, sample(89), 180, relative=True, offset=90)
        self.assertEqual(motion.execute.await_count, 1)
        self.assertAlmostEqual(motion.execute.await_args.args[2][0], 90)

    async def test_taped_relative_turn_compensates_for_shortfall(self):
        obs = sample(0)
        obs.cube.finger_friction = {"arm_fixed_finger": 2, "arm_moving_finger": 2}
        motion = AsyncMock()
        motion.execute.return_value = SimpleNamespace(observation=sample(-90))
        with patch(
            "controller.turn.top_layer",
            side_effect=lambda yaw: SimpleNamespace(grasp=(yaw, 0, 0, 0, 0)),
        ):
            await turn(motion, obs, -90, relative=True)
        self.assertAlmostEqual(motion.execute.await_args.args[2][0], -91.6)

    def test_body_alignment_uses_one_common_quarter_turn(self):
        cube = sample(-180).cube
        cube.turn = (-180.5, -179.8)
        self.assertAlmostEqual(cube.alignment_error_deg, 0.5)
        cube.turn = (0, 90)
        self.assertGreater(cube.alignment_error_deg, 2)
        cube.turn = None
        self.assertGreater(cube.alignment_error_deg, 2)

    def test_reseat_after_side_face_roll(self):
        obs = sample(90.28)
        c = obs.cube
        c.fixture = (0.22, 0, 0)
        c.position_m = (0.22008, -0.00005, 0.0305)
        c.supported = True
        c.fixture_hit = False
        c.contacts.clear()
        c.top_face = "+X"
        c.piece_error_deg = 0.63
        c.quaternion_wxyz = (0.7071069, 0.00083, -0.7071057, 0.00083)
        verify_reseat(obs)
        c.quaternion_wxyz = (0.7660444, 0, -0.6427876, 0)
        with self.assertRaisesRegex(RuntimeError, "tilt"):
            verify_reseat(obs)
