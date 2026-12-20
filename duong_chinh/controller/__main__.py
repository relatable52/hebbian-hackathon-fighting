import argparse
import asyncio
import json
import math
from pathlib import Path

from hebbian_rua import RuaClient

from .body import body_cycle
from .grasp import Grasp, check_cube, verify_top
from .kinematics import BODY_GRASPS, REST, top_layer
from .motion import Motion, near
from .observations import Observer
from .turn import quarter_target, remaining, turn


async def main(
    action: str, directory: Path, port: int, target: float, axis: str
) -> None:
    async with RuaClient(server=f"http://127.0.0.1:{port}") as client:
        robot = await client.state()
        if (
            robot.robot != "so101-mujoco"
            or len(robot.arms) != 1
            or robot.arms[0].arm != "arm"
        ):
            raise RuntimeError("Expected the local single-arm SO-101 simulator")
        observer = Observer(client.arm("arm"), directory)
        obs = await observer.read()
        if action == "observe":
            print(json.dumps(obs.summary(), indent=2))
            return
        if any(
            abs(a - b) > 1e-5
            for a, b in zip(obs.cube.fixture, (0.22, 0, 0), strict=True)
        ):
            raise RuntimeError("Restart with the default fixture")
        async with client.session(record=False):
            await run_skill(observer, action, target, axis)


async def run_skill(observer, action, target, axis):
    obs = await observer.begin_skill()
    # A fresh movement baseline cannot establish that the cube is seated.
    if action not in {"release", "release-body"} and (
        not obs.cube.supported
        or obs.cube.on_table
        or obs.cube.turn is None
        or math.dist(obs.cube.position_m, (*obs.cube.fixture[:2], 0.0305)) > 0.002
        or abs(math.remainder(obs.cube.lower_yaw_deg, 90)) >= 3
    ):
        raise RuntimeError("Expected a seated cube with a known top face")
    if action in {
        "grasp-body",
        "release-body",
        "check-body",
        "lift-body",
        "drop-body",
        "spin-body",
        "flex-body",
        "spin-flex",
        "place-table",
    }:
        await body_cycle(Motion(observer), action, axis)
        return
    relative = action in {"turn-cw", "turn-ccw"}
    turning = relative or action == "turn"
    start = obs.cube.relative_angle
    offset = 0
    if relative:
        target = quarter_target(start, action)
        # Keep this symmetry choice fixed across the grasp and turn.
        offset = round((start + obs.cube.lower_yaw_deg) / 90) * 90
    # IK uses world yaw, whereas the no-turn check measures relative rotation.
    angle = start + obs.cube.lower_yaw_deg - offset
    print(f"Measured top {start:+.2f}°, grasp yaw {angle:+.2f}°", flush=True)
    if turning:
        check_cube(obs, start)
        remaining(obs, target, relative=relative)
        if max(abs(t - target) for t in obs.cube.turn) <= 5:
            print("Already within target tolerance")
            return
    plan = top_layer(angle)
    motion = Motion(observer)
    grasp = Grasp(motion, plan)
    if action != "release":
        check_cube(obs, start)
        if near(obs, REST, 0.14):
            check_cube((await grasp.approach()).observation, start)
        if action == "approach":
            if not near(await observer.read(), plan.approach):
                raise RuntimeError("Expected folded arm or approach pose")
            return
        if near(await observer.read(), plan.approach):
            check_cube((await grasp.align()).observation, start)
        if action == "align":
            if not near(await observer.read(), plan.aligned):
                raise RuntimeError("Expected alignment pose")
            return
        if not (await observer.read()).cube.top_grasp:
            await grasp.grip()
        verified = await verify_top(motion, start)
        print(verified.phase, "on both fingers across three samples", flush=True)
        if action == "grasp-top":
            return
        if turning:
            grasp = await turn(
                motion, verified.observation, target, relative=relative, offset=offset
            )
    if not near(await observer.read(), grasp.plan.approach):
        await grasp.release()
        await grasp.retract()
    final = await grasp.return_home()
    if turning:
        check_cube(final.observation, final.observation.cube.relative_angle)
        if max(abs(t - target) for t in final.observation.cube.turn) > 5:
            raise RuntimeError(f"Turn outside tolerance: {final.observation.cube.turn}")
    else:
        check_cube(final.observation, start)
    print("PASS: folded, top angle range", final.observation.cube.turn)


parser = argparse.ArgumentParser()
parser.add_argument(
    "action",
    choices=[
        "grasp-body",
        "release-body",
        "check-body",
        "lift-body",
        "drop-body",
        "spin-body",
        "flex-body",
        "spin-flex",
        "place-table",
        "observe",
        "approach",
        "align",
        "grasp-top",
        "release",
        "check-grasp",
        "turn",
        "turn-cw",
        "turn-ccw",
    ],
)
parser.add_argument("directory", type=Path)
parser.add_argument("--port", type=int, default=8792)
parser.add_argument("--target", type=float, default=90)
parser.add_argument("--axis", choices=BODY_GRASPS, default="x")
args = parser.parse_args()
try:
    asyncio.run(main(args.action, args.directory, args.port, args.target, args.axis))
except TimeoutError as error:
    raise SystemExit(
        "Timed out waiting for fresh feedback or motion completion."
    ) from error
except (RuntimeError, FileNotFoundError) as error:
    raise SystemExit(str(error)) from error
