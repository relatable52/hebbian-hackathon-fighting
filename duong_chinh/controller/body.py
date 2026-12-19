"""Verify a grasp spanning the cube body with an optional short lift test."""

import time

from .grasp import Grasp
from .kinematics import REST, whole_cube
from .motion import Motion, healthy, near
from .observations import Observation


def seated(obs: Observation) -> None:
    cube = obs.cube
    if (
        cube.warnings
        or cube.fixture_hit
        or not cube.supported
        or cube.lower >= 3
        or max(abs(t) for t in cube.turn) > 2
    ):
        raise RuntimeError(f"Expected a seated aligned cube: {cube}")


async def body_cycle(motion: Motion, action: str) -> None:
    plan, lift = whole_cube()
    grasp = Grasp(motion, plan)
    obs = await motion.observe.read()
    if action != "release-body":
        seated(obs)
        if near(obs, REST, 0.14):
            seated((await grasp.approach()).observation)
        if near(await motion.observe.read(), plan.approach):
            seated((await grasp.align()).observation)
        if not (await motion.observe.read()).cube.body_grasp:
            await grasp.grip()
        for _ in range(3):
            obs = await motion.observe.read(after=time.time())
            healthy(obs)
            seated(obs)
            if not obs.cube.body_grasp:
                raise RuntimeError(
                    f"Body grasp unconfirmed: {obs.cube.contacts}. Use just release-body"
                )
        print("Body contact verified across three samples", flush=True)
        if action == "grasp-body":
            return
        initial = obs.cube.position_m[2]
        await motion.move("Test lift", lift, 0.11)
        passed = True
        for _ in range(5):
            obs = await motion.observe.read(after=time.time())
            healthy(obs)
            c = obs.cube
            rise = (c.position_m[2] - initial) * 1000
            print(
                f"Rise {rise:.2f} mm; fixture contact {c.supported}; body grasp {c.body_grasp}; yaw {c.lower:.2f}; x {c.position_m[0]*1000:.2f}",
                flush=True,
            )
            passed &= (
                rise >= 2
                and not c.supported
                and c.body_grasp
                and not c.fixture_hit
                and not c.warnings
                and c.lower < 3
                and max(map(abs, c.turn)) < 2
            )
        await motion.move("Reseat", plan.grasp, 0.11)
    else:
        passed = True
    await grasp.release()
    await grasp.retract()
    final = await grasp.return_home()
    seated(final.observation)
    if not passed:
        raise RuntimeError("Body lift verification failed")
    print("PASS: released and seated", flush=True)
