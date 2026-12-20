"""Offline tests for the taught physical sequence. Run with the RUA Python."""
import unittest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace as NS
import numpy as np
from test_key_servo import reference_views
try:
    import key_pick_hw as k
except ModuleNotFoundError as exc:
    if exc.name != "hebbian_rua":
        raise
    raise unittest.SkipTest("Use the project RUA environment.") from exc


class Handoff(unittest.TestCase):
    def test_registration_requires_same_fixture_even_when_centered(self):
        views = reference_views()
        ref = views[0]
        self.assertTrue(k.registered(views, ref))
        for change in [dict(q=[.016, 0, 0, 0, 0]), dict(head=[148, 89]), dict(angle=-5)]:
            self.assertFalse(k.registered(views, ref | change))

    def test_close_view_registration(self):
        test = np.random.default_rng(42).integers(0, 256, (240, 320), dtype=np.uint8)
        template = test[40:110, 50:110]
        score, offset = k.match(np.roll(test, (3, -2), (0, 1)), template, (50, 40))
        self.assertAlmostEqual(score, 1., places=5)
        self.assertEqual(offset, (-2, 3))
        self.assertLess(k.match(np.zeros_like(test), template, (50, 40))[0], .72)


class Sequence(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cycle = c = k.Pickup.__new__(k.Pickup)
        c.s = NS(gripper_opening=.38, position=[328, 24, 48])
        c.at = "bridge"
        self.moves = []
        self.jaws = []
        self.gap, self.slip = .056, False

        async def move(name):
            c.at = name
            self.moves.append(name)
            if name in k.RISE:
                c.s.position = [328, 24, 60 + 8*k.RISE.index(name)]
                if self.slip:
                    c.s.gripper_opening = .017
            elif name == k.PINCH:
                c.s.position = [328, 24, 48 if k.open_jaw(c.s) else 53]

        async def jaw(gap):
            self.jaws.append(gap)
            c.s.gripper_opening = gap or self.gap
            c.s.position = [329, 24, 53]
            result = NS(gripper=NS(kind="stopped_short"))
            c.s.last_command = NS(phase=NS(completion=result))

        c.move, c.jaw = move, jaw
        c.near = lambda: True
        c.recheck = AsyncMock()
        c.side_check = AsyncMock(return_value=True)
        self.enterContext(patch.object(k, "xyz", lambda s: s.position))
        self.enterContext(patch.object(k.asyncio, "sleep", AsyncMock()))

    async def test_success_returns_to_support_then_retracts(self):
        self.assertTrue(await self.cycle.approach())
        self.assertEqual(self.jaws, [0., .36])
        self.assertEqual(self.moves[:14], list(k.APPROACH+k.RISE))
        self.assertEqual(self.moves[14:18], [*k.RISE[-2::-1], k.PINCH])
        self.assertEqual(self.moves[-1], "start")

    async def test_missing_key_prevents_closure(self):
        self.cycle.side_check.side_effect = [True, True, False]
        self.assertFalse(await self.cycle.approach())
        self.assertEqual(self.jaws, [])
        self.assertEqual(self.moves[-1], "start")

    async def test_empty_closure_prevents_lift(self):
        self.gap = .013
        self.assertFalse(await self.cycle.approach())
        self.assertNotIn(k.RISE[0], self.moves)
        self.assertEqual(self.jaws, [0., .36])

    async def test_slip_stops_ascent(self):
        self.slip = True
        self.assertFalse(await self.cycle.approach())
        self.assertEqual(self.moves[10:12], [k.RISE[0], k.PINCH])
        self.assertEqual(self.jaws, [0., .36])
