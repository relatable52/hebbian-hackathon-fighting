"""Acceptance checks for a rotated cube resting on the workbench."""

import math
import unittest

from .observations import CubeState
from .table import check_above_fixture, heading, prepare, verify_fixture, verify_table


class TableTests(unittest.TestCase):
    def test_only_x_supported(self):
        with self.assertRaises(RuntimeError):
            prepare("y", None)

    def test_resting_red_face_up(self):
        half = 0.5**0.5
        c = CubeState.model_construct(
            contacts=[],
            on_table=True,
            supported=False,
            table_contact_steps=90,
            fixture_hit=False,
            warnings=0,
            quaternion_wxyz=(half, 0, -half, 0),
            piece_error_deg=0.5,
            position_m=(0.265, 0.085, 0.0285),
        )
        goal = (0.256, 0.088)
        verify_table(c, 90, goal)
        for field, value in [
            ("contacts", [object()]),
            ("on_table", False),
            ("supported", True),
            ("table_contact_steps", 91),
            ("fixture_hit", True),
            ("warnings", 1),
            ("quaternion_wxyz", (1, 0, 0, 0)),
            ("piece_error_deg", 5),
            ("piece_error_deg", None),
            ("piece_error_deg", 3.01),
            ("position_m", (0.265, 0.085, 0.045)),
            ("position_m", (0.36, 0.085, 0.0285)),
        ]:
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                verify_table(c.model_copy(update={field: value}), 90, goal)

    def test_returned_red_face_up(self):
        half = 0.5**0.5
        c = CubeState.model_construct(
            fixture=(0.22, 0, 0),
            position_m=(0.22, 0, 0.0305),
            quaternion_wxyz=(half, 0, -half, 0),
            contacts=[],
            on_table=False,
            supported=True,
            fixture_hit=False,
            warnings=0,
            piece_error_deg=0.5,
        )
        self.assertAlmostEqual(heading(c), 0)
        # A -16 degree yaw after rolling the red face up.
        a = math.radians(-16)
        u, v = half * math.cos(a / 2), half * math.sin(a / 2)
        turned = c.model_copy(update={"quaternion_wxyz": (u, v, -u, v)})
        self.assertAlmostEqual(heading(turned), a)
        with self.assertRaises(RuntimeError):
            verify_fixture(turned)
        raised = c.model_copy(
            update={"position_m": (0.221, -0.002, 0.069), "rim_clearance_mm": 8}
        )
        check_above_fixture(raised)
        for update in [
            {"position_m": (0.221, 0.012, 0.069)},
            {"rim_clearance_mm": 0},
            {"quaternion_wxyz": turned.quaternion_wxyz},
            {"quaternion_wxyz": (1, 0, 0, 0)},
        ]:
            with self.subTest(update=update), self.assertRaises(RuntimeError):
                check_above_fixture(raised.model_copy(update=update))
        verify_fixture(c)
        for field, value in [
            ("contacts", [object()]),
            ("supported", False),
            ("on_table", True),
            ("fixture_hit", True),
            ("warnings", 1),
            ("quaternion_wxyz", (1, 0, 0, 0)),
            ("quaternion_wxyz", (0.5, 0.5, -0.5, 0.5)),
            ("position_m", (0.22, 0, 0.035)),
            ("piece_error_deg", 4),
        ]:
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                verify_fixture(c.model_copy(update={field: value}))
