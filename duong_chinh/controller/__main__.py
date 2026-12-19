import argparse
import asyncio
import json
from pathlib import Path

from hebbian_rua import RuaClient

from .body import body_cycle
from .grasp import Grasp, check_cube, verify_top
from .kinematics import REST, top_layer
from .motion import Motion, near
from .observations import Observer
from .turn import remaining, turn


async def main(action: str, directory: Path, port: int, target: float) -> None:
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
        if action in {"grasp-body", "release-body", "check-body"}:
            async with client.session(record=False):
                await body_cycle(Motion(observer), action)
            return
        start = obs.cube.relative_angle
        # IK uses world yaw, whereas the no-turn check measures relative rotation.
        angle = start + obs.cube.lower_yaw_deg
        print(f"Measured top {start:+.2f}°, grasp yaw {angle:+.2f}°", flush=True)
        if action == "turn":
            check_cube(obs, start)
            remaining(obs, target)
            if max(abs(t - target) for t in obs.cube.turn) <= 5:
                print("Already within target tolerance")
                return
        plan = top_layer(angle)
        motion = Motion(observer)
        grasp = Grasp(motion, plan)
        async with client.session(record=False):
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
                print(
                    verified.phase, "on both fingers across three samples", flush=True
                )
                if action == "grasp-top":
                    return
                if action == "turn":
                    grasp = await turn(motion, verified.observation, target)
            if not near(await observer.read(), grasp.plan.approach):
                await grasp.release()
                await grasp.retract()
            final = await grasp.return_home()
            if action == "turn":
                check_cube(final.observation, final.observation.cube.relative_angle)
                if max(abs(t - target) for t in final.observation.cube.turn) > 5:
                    raise RuntimeError(
                        f"Turn outside tolerance: {final.observation.cube.turn}"
                    )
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
        "observe",
        "approach",
        "align",
        "grasp-top",
        "release",
        "check-grasp",
        "turn",
    ],
)
parser.add_argument("directory", type=Path)
parser.add_argument("--port", type=int, default=8792)
parser.add_argument("--target", type=float, default=90)
args = parser.parse_args()
try:
    asyncio.run(main(args.action, args.directory, args.port, args.target))
except TimeoutError as error:
    raise SystemExit(
        "Timed out waiting for fresh feedback or motion completion."
    ) from error
except (RuntimeError, FileNotFoundError) as error:
    raise SystemExit(str(error)) from error
