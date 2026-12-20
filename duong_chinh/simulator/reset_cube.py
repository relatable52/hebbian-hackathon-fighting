"""Manual cube recovery for the connected MuJoCo workbench."""

import argparse
import copy
import json
import time
import uuid
from pathlib import Path

import mujoco as mj
import numpy as np
from layers import ROTATIONS


def place_cube(model, data, solved=False):
    """Check the destination in a copy before changing only cube joints."""
    core = model.body("core").id
    cube_bodies = model.body_parentid == core
    cube_bodies[core] = True
    cube_geoms = cube_bodies[model.geom_bodyid]
    cube_dofs = cube_bodies[model.dof_bodyid]
    if np.any(abs(data.qvel[~cube_dofs]) > 0.02):
        raise RuntimeError("Wait for the arm to stop before resetting the cube.")

    trial = copy.copy(data)
    base = trial.joint("base").qpos
    start = model.joint("base").qposadr[0]
    base[:] = model.qpos0[start : start + 7]
    if solved:
        for i in np.flatnonzero(model.body_parentid == core):
            j = model.body_jntadr[i]
            start = model.jnt_qposadr[j]
            q = trial.joint(j).qpos
            q[:] = model.qpos0[start : start + len(q)]
    else:
        # Snap the whole puzzle to the nearest square orientation in the fixture.
        frame = data.body("fixture").xmat.reshape(3, 3)
        local = frame.T @ data.body("core").xmat.reshape(3, 3)
        nearest = ROTATIONS[np.argmax(ROTATIONS.reshape(-1, 9) @ local.ravel())]
        mj.mju_mat2Quat(base[3:], (frame @ nearest).ravel())

    mj.mj_fwdPosition(model, trial)
    for contact in trial.contact:
        a, b = contact.geom
        if cube_geoms[b]:
            a, b = b, a
        if not cube_geoms[a] or cube_geoms[b]:
            continue
        if model.geom_bodyid[b] == model.body("fixture").id:
            if contact.dist < -0.0002:
                raise RuntimeError(
                    "A layer would intersect the fixture. Use just reset-cube solved to discard the scramble."
                )
        else:
            raise RuntimeError(
                "The arm blocks the fixture. Clear the fingers before resetting."
            )

    data.qpos[:] = trial.qpos
    data.qvel[cube_dofs] = 0
    data.qacc_warmstart[cube_dofs] = 0
    mj.mj_forward(model, data)


class CubeReset:
    def __init__(self, directory):
        self.path = directory / "cube-reset-request"
        self.session = uuid.uuid4().hex
        self.result = {"session": self.session}

    def apply(self, model, data):
        if not self.path.exists():
            return False
        raw = self.path.read_bytes()
        self.path.unlink()
        try:
            request = json.loads(raw)
            if (
                request["session"] != self.session
                or request["expires"] < time.time()
                or request["mode"] not in ("keep", "solved")
                or not isinstance(request["id"], str)
            ):
                return False
        except (ValueError, TypeError, KeyError):
            return False
        self.result = {"session": self.session, "id": request["id"]}
        try:
            place_cube(model, data, request["mode"] == "solved")
        except RuntimeError as error:
            self.result["error"] = str(error)
            return False
        return True


def request_reset(directory, mode):
    state = directory / "cube-state.json"
    message = "Start or restart the connected simulator with just sim or just sim-tape."
    if not state.exists():
        raise SystemExit(message)
    status = json.loads(state.read_bytes())
    if "cube_reset" not in status or time.time() - status["timestamp"] > 1:
        raise SystemExit(message)
    token = uuid.uuid4().hex
    request = directory / "cube-reset-request"
    tmp = request.with_suffix("." + token)
    tmp.write_text(
        json.dumps(
            {
                "session": status["cube_reset"]["session"],
                "id": token,
                "mode": mode,
                "expires": time.time() + 2,
            }
        )
    )
    tmp.replace(request)
    start = None
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        time.sleep(0.04)
        status = json.loads(state.read_bytes())
        result = status.get("cube_reset", {})
        if result.get("id") != token:
            continue
        if "error" in result:
            raise SystemExit(result["error"])
        if start is None:
            start = status["simulation_seconds"]
        if status["simulation_seconds"] - start < 0.2:
            continue
        center = np.array(status["position_m"])
        if (
            status["supported"]
            and not status["contacts"]
            and np.linalg.norm(center - [*status["fixture"][:2], 0.0305]) < 0.002
        ):
            print(f"Cube seated with {status['top_face']} up. Arm unchanged.")
            return
        raise SystemExit(
            "Reset applied but seating could not be verified. Check just observe."
        )
    raise SystemExit("Reset not confirmed. Check just observe.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("mode", choices=["keep", "solved"])
    args = parser.parse_args()
    request_reset(args.directory, args.mode)
