"""Check the actual workbench scene without opening a window or starting RUA."""

import os
from unittest.mock import patch

import mujoco as mj
import numpy as np
from reach import Study
from run import build_scene
from workbench import apply_tape


def check_tape() -> None:
    study = Study()
    expected = study.m.geom_friction.copy()
    expected[study.fingers, 0] = 2
    with patch.dict(os.environ, FINGER_FRICTION="2"):
        apply_tape(study.m)
    np.testing.assert_array_equal(study.m.geom_friction, expected)
    offset, grip = study.fit(0.138, whole=True)
    # Slight overlap creates contact pairs without stepping the live simulator.
    study.place(0.138, offset - 0.0002, grip - 0.015)
    for finger in study.fingers:
        contacts = [
            c
            for c in study.d.contact
            if finger in c.geom and any(g in study.top + study.lower for g in c.geom)
        ]
        assert contacts and all(np.all(c.friction[:2] == 2) for c in contacts)
    print("PASS: both finger contacts use the tape coefficient.")


def main() -> None:
    model, data = build_scene()
    assert model.nmocap == 0 and model.nu == 6
    assert model.joint("base").type[0] == mj.mjtJoint.mjJNT_FREE
    holder = model.body("fixture").id
    core = model.body("core").id
    robot = {i for i in range(model.nbody) if model.body(i).name.startswith("arm_")}
    puzzle = {holder, core, *np.flatnonzero(model.body_parentid == core)}
    assert len(puzzle) == 28 and robot
    initial = data.xpos[core].copy()
    assert np.allclose(initial - data.xpos[holder], [0, 0, 0.02855])
    assert np.allclose(data.xmat[core], data.xmat[holder])
    assert np.isclose(
        data.xpos[holder, 2] - 0.002,
        data.geom("tabletop").xpos[2] + model.geom("tabletop").size[2],
    )
    for _ in range(100):
        mj.mj_step(model, data, nstep=20)
        pairs = model.geom_bodyid[data.contact.geom]
        for a, b in pairs:
            if (a in robot and b in puzzle) or (b in robot and a in puzzle):
                raise AssertionError(
                    f"Robot contact: {model.body(a).name}, {model.body(b).name}"
                )
    drift = np.linalg.norm(data.xpos[core] - initial) * 1000
    assert holder in pairs and drift < 0.2 and not data.warning.number.any()
    print(
        f"PASS: passive cube seated, drift {drift:.3f} mm, no robot contact with puzzle."
    )


if __name__ == "__main__":
    main()
    check_tape()
