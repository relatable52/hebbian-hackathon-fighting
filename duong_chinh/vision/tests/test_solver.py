"""Tests for 3x3x3 cube geometry, Kociemba solver, and single-arm move compiler."""

from __future__ import annotations

import random

import magiccube
import pytest
from cube_vision.cube_model import (
    SOLVED_FACELETS,
    CubeOrientation,
    CubeState,
    all_orientations,
    apply_moves,
    check_cubie_invariants,
    is_solved_any_orientation,
)
from cube_vision.solver import (
    compile_for_single_arm,
    simulate_compiled_plan,
    solve_cube,
)

ALL_FACE_MOVES = [
    f"{face}{suffix}"
    for face in ("U", "R", "F", "D", "L", "B")
    for suffix in ("", "'", "2")
]


def _random_scramble(rng: random.Random, length: int = 20) -> list[str]:
    moves: list[str] = []
    last_face = ""
    for _ in range(length):
        candidates = [m for m in ALL_FACE_MOVES if m[0] != last_face]
        move = rng.choice(candidates)
        moves.append(move)
        last_face = move[0]
    return moves


def test_all_24_orientations_reachable() -> None:
    orientations = all_orientations()
    assert len(orientations) == 24
    # Every face should appear on top in exactly 4 orientations
    for face in ("U", "R", "F", "D", "L", "B"):
        assert sum(1 for o in orientations if o.top == face) == 4


def test_single_moves_match_magiccube_and_kociemba() -> None:
    """Verify every single face move matches Kociemba's expected facelet definitions."""
    # Mapping from magiccube's default colors (W=U, R=R, G=F, Y=D, O=L, B=B) to Kociemba faces.
    color_to_face = {"W": "U", "R": "R", "G": "F", "Y": "D", "O": "L", "B": "B"}
    for move in ALL_FACE_MOVES:
        ours = apply_moves(SOLVED_FACELETS, [move])
        valid, reason = check_cubie_invariants(ours)
        assert valid, f"Move {move} produced invalid state: {reason}"

        # Solve via Kociemba and verify applying the solution returns to solved
        sol = solve_cube(ours)
        after = apply_moves(ours, sol)
        assert after == SOLVED_FACELETS

        # Also cross-check against magiccube's independent 3x3 simulator
        mc = magiccube.Cube(3)
        mc.rotate(move)
        # magiccube.get_kociemba_facelet_colors() returns faces in U, R, F, D, L, B order
        mc_str = "".join(color_to_face[c] for c in mc.get_kociemba_facelet_colors())
        assert ours == mc_str, f"Mismatch with magiccube on move {move}"


@pytest.mark.parametrize("seed", range(10))
def test_random_scrambles_solve_and_compile_single_arm(seed: int) -> None:
    rng = random.Random(seed)
    scramble = _random_scramble(rng, length=25)
    scrambled = apply_moves(SOLVED_FACELETS, scramble)

    valid, reason = check_cubie_invariants(scrambled)
    assert valid, reason

    solution = solve_cube(scrambled)
    assert len(solution) <= 24
    assert apply_moves(scrambled, solution) == SOLVED_FACELETS

    # Compile with full reorientations (x, y, z) and replay physically
    plan = compile_for_single_arm(solution)
    final_state = simulate_compiled_plan(scrambled, plan)
    assert final_state.is_solved()
    assert plan.num_turns == len(solution)

    # Also test restricted single-flip-axis mode (only x/x' flips + y/y' yaws, no z rolls)
    restricted_plan = compile_for_single_arm(
        solution,
        allow_z_roll=False,
        allow_double_rotations=False,
    )
    final_restricted = simulate_compiled_plan(scrambled, restricted_plan)
    assert final_restricted.is_solved()
    assert restricted_plan.num_turns == len(solution)
    for action in restricted_plan.actions:
        if action.kind == "reorient":
            assert action.rotation in {"x", "x'", "y", "y'"}


def test_already_solved_cube() -> None:
    assert solve_cube(SOLVED_FACELETS) == []
    plan = compile_for_single_arm([])
    assert plan.actions == ()
    assert plan.total_reorientation_cost == 0.0


def test_rotated_cube_orientation_and_solving() -> None:
    state = CubeState()
    state.apply_reorientation("x")
    state.apply_reorientation("y'")
    assert state.is_solved()
    # Apply physical top turns after reorienting
    state.apply_physical_top_turn("U")
    state.apply_reorientation("z")
    state.apply_physical_top_turn("U'")
    assert not state.is_solved()

    # Solve in the current physical frame (centers normalized automatically)
    sol = solve_cube(state.to_kociemba_string())
    plan = compile_for_single_arm(sol, initial_orientation=CubeOrientation())
    final = simulate_compiled_plan(state.facelets, plan)
    assert is_solved_any_orientation(final.facelets)


def test_invalid_cube_parities_rejected() -> None:
    # Single edge flip: swap UF (7, 19)
    chars = list(SOLVED_FACELETS)
    chars[7], chars[19] = chars[19], chars[7]
    valid, reason = check_cubie_invariants("".join(chars))
    assert not valid
    assert "Edge orientation parity" in reason

    # Single corner twist: cycle URF (8, 9, 20)
    chars = list(SOLVED_FACELETS)
    chars[8], chars[9], chars[20] = chars[9], chars[20], chars[8]
    valid, reason = check_cubie_invariants("".join(chars))
    assert not valid
    assert "Corner twist parity" in reason

    # Two-edge swap only (odd permutation parity): swap UF (7,19) and UR (5,10)
    chars = list(SOLVED_FACELETS)
    chars[7], chars[5] = chars[5], chars[7]
    chars[19], chars[10] = chars[10], chars[19]
    valid, reason = check_cubie_invariants("".join(chars))
    assert not valid
    assert "Permutation parity" in reason
