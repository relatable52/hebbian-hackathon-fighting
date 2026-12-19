"""Kociemba 3x3x3 solver wrapper and optimal single-arm fixture move compiler."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Literal

import kociemba

from cube_vision.cube_model import (
    SOLVED_FACELETS,
    CubeOrientation,
    CubeState,
    all_orientations,
    check_cubie_invariants,
    is_solved_any_orientation,
    normalize_to_centers,
    parse_moves,
)

# Maps physical top-layer Singmaster turn to workbench yaw angle (CCW positive from above).
TOP_TURN_YAW_DEG: dict[str, int] = {
    "U": -90,
    "U'": 90,
    "U2": 180,
}

ROTATION_DESCRIPTIONS: dict[str, str] = {
    "x": "Tilt front face to top (90 deg around R axis)",
    "x'": "Tilt back face to top (-90 deg around R axis)",
    "x2": "Flip bottom face to top (180 deg around R axis)",
    "y": "Yaw whole cube CW viewed from above (-90 deg yaw)",
    "y'": "Yaw whole cube CCW viewed from above (+90 deg yaw)",
    "y2": "Yaw whole cube 180 deg viewed from above",
    "z": "Roll left face to top (90 deg around F axis)",
    "z'": "Roll right face to top (-90 deg around F axis)",
    "z2": "Roll bottom face to top (180 deg around F axis)",
}


@dataclass(frozen=True)
class ReorientAction:
    """Whole-cube reorientation in the fixture (lift/rotate/tip and reseat)."""

    rotation: str
    description: str
    cost: float
    kind: Literal["reorient"] = "reorient"


@dataclass(frozen=True)
class TurnTopAction:
    """Physical turn of the cube's top layer while lower layers sit in the fixture."""

    logical_move: str
    top_move: str
    yaw_deg: int
    kind: Literal["turn_top"] = "turn_top"


RobotAction = ReorientAction | TurnTopAction


@dataclass(frozen=True)
class CompiledPlan:
    """Complete single-arm execution plan for solving a cube in a fixed fixture."""

    logical_moves: tuple[str, ...]
    actions: tuple[RobotAction, ...]
    initial_orientation: CubeOrientation
    final_orientation: CubeOrientation
    total_reorientation_cost: float

    @property
    def num_turns(self) -> int:
        return sum(1 for a in self.actions if isinstance(a, TurnTopAction))

    @property
    def num_reorientations(self) -> int:
        return sum(1 for a in self.actions if isinstance(a, ReorientAction))

    def format_summary(self) -> str:
        lines = [
            f"Logical solution ({len(self.logical_moves)} moves): "
            + (" ".join(self.logical_moves) if self.logical_moves else "(already solved)"),
            (f"Compiled single-arm plan: {self.num_turns} top-layer turns, "
            f"{self.num_reorientations} reorientations "
            f"(reorient cost={self.total_reorientation_cost:.1f})"),
        ]
        for idx, action in enumerate(self.actions, start=1):
            if isinstance(action, ReorientAction):
                lines.append(
                    f"  {idx:2d}. REORIENT {action.rotation:<2s}  — {action.description}"
                )
            else:
                lines.append(
                    f"  {idx:2d}. TURN_TOP {action.top_move:<2s}  "
                    f"(yaw={action.yaw_deg:+4d} deg, logical={action.logical_move})"
                )
        return "\n".join(lines)


def default_reorient_costs(
    *,
    flip_cost: float = 2.0,
    yaw_cost: float = 1.0,
    allow_z_roll: bool = True,
    allow_double_rotations: bool = True,
) -> dict[str, float]:
    """Build a cost table for primitive whole-cube reorientations.

    Set `allow_z_roll=False` if the arm only tips along front/back (x/x') plus yaw (y/y').
    """
    costs: dict[str, float] = {
        "y": yaw_cost,
        "y'": yaw_cost,
        "x": flip_cost,
        "x'": flip_cost,
    }
    if allow_double_rotations:
        costs["y2"] = yaw_cost * 1.4
        costs["x2"] = flip_cost * 1.7
    if allow_z_roll:
        costs["z"] = flip_cost
        costs["z'"] = flip_cost
        if allow_double_rotations:
            costs["z2"] = flip_cost * 1.7
    return costs


def validate_facelets(facelets: str) -> tuple[bool, str]:
    """Validate a 54-char facelet string (automatically normalizing centers if needed)."""
    if len(facelets) != 54:
        return False, f"Expected 54 facelets, got {len(facelets)}"
    try:
        normalized = normalize_to_centers(facelets)
    except ValueError as exc:
        return False, str(exc)
    return check_cubie_invariants(normalized)


def solve_cube(facelets: str) -> list[str]:
    """Return a near-optimal Kociemba solution as a list of Singmaster move tokens.

    Accepts any 54-char facelet string whose centers are 6 distinct face labels.
    Returns an empty list if the cube is already solved.
    """
    normalized = normalize_to_centers(facelets)
    valid, reason = check_cubie_invariants(normalized)
    if not valid:
        raise ValueError(f"Unsolvable or invalid cube state: {reason}")
    if normalized == SOLVED_FACELETS or is_solved_any_orientation(normalized):
        return []
    raw_solution: str = kociemba.solve(normalized)
    return parse_moves(raw_solution)


def _all_pairs_shortest_reorientations(
    reorient_costs: dict[str, float],
) -> dict[tuple[CubeOrientation, CubeOrientation], tuple[float, tuple[str, ...]]]:
    """Compute shortest primitive reorientation sequence between all 24x24 orientation pairs."""
    orientations = all_orientations()
    shortest: dict[
        tuple[CubeOrientation, CubeOrientation], tuple[float, tuple[str, ...]]
    ] = {}
    for src in orientations:
        dist: dict[CubeOrientation, float] = {src: 0.0}
        path: dict[CubeOrientation, tuple[str, ...]] = {src: ()}
        heap: list[tuple[float, int, CubeOrientation]] = [(0.0, 0, src)]
        counter = 0
        while heap:
            cost, _, cur = heapq.heappop(heap)
            if cost > dist[cur]:
                continue
            for rot, step_cost in reorient_costs.items():
                nxt = cur.rotate(rot)
                new_cost = cost + step_cost
                if new_cost + 1e-9 < dist.get(nxt, float("inf")):
                    dist[nxt] = new_cost
                    path[nxt] = (*path[cur], rot)
                    counter += 1
                    heapq.heappush(heap, (new_cost, counter, nxt))
        for dst, d in dist.items():
            shortest[(src, dst)] = (d, path[dst])
    return shortest


DEFAULT_ORIENTATION = CubeOrientation()


def compile_for_single_arm(
    moves: str | list[str] | tuple[str, ...],
    *,
    initial_orientation: CubeOrientation = DEFAULT_ORIENTATION,
    reorient_costs: dict[str, float] | None = None,
    flip_cost: float = 2.0,
    yaw_cost: float = 1.0,
    allow_z_roll: bool = True,
    allow_double_rotations: bool = True,
) -> CompiledPlan:
    """Compile a Singmaster move sequence into minimum-cost top-layer turns + reorientations.

    Uses dynamic programming over the 24 cube orientations so each face turn is executed
    with the target face on physical TOP (U) while minimizing total reorientation cost.
    """
    move_list = parse_moves(moves)
    if not move_list:
        return CompiledPlan(
            logical_moves=(),
            actions=(),
            initial_orientation=initial_orientation,
            final_orientation=initial_orientation,
            total_reorientation_cost=0.0,
        )

    costs = (
        dict(reorient_costs)
        if reorient_costs is not None
        else default_reorient_costs(
            flip_cost=flip_cost,
            yaw_cost=yaw_cost,
            allow_z_roll=allow_z_roll,
            allow_double_rotations=allow_double_rotations,
        )
    )
    orientations = all_orientations()
    shortest = _all_pairs_shortest_reorientations(costs)

    # DP state: dp[ori] = (min_cost, list_of_actions_so_far)
    dp: dict[CubeOrientation, tuple[float, list[RobotAction]]] = {
        initial_orientation: (0.0, [])
    }

    for move in move_list:
        face = move[0]
        if face not in ("U", "R", "F", "D", "L", "B"):
            raise ValueError(f"Expected face move U/R/F/D/L/B, got {move!r}")
        suffix = move[1:]
        top_move = f"U{suffix}"
        turn_action = TurnTopAction(
            logical_move=move,
            top_move=top_move,
            yaw_deg=TOP_TURN_YAW_DEG[top_move],
        )

        # Valid orientations after reorienting have `face` sitting on physical TOP.
        target_orientations = [o for o in orientations if o.top == face]
        next_dp: dict[CubeOrientation, tuple[float, list[RobotAction]]] = {}

        for dst in target_orientations:
            best_cost = float("inf")
            best_actions: list[RobotAction] | None = None
            for src, (src_cost, src_actions) in dp.items():
                if (src, dst) not in shortest:
                    continue
                trans_cost, rots = shortest[(src, dst)]
                cand_cost = src_cost + trans_cost
                # Slight tie-break favoring fewer primitive actions
                if cand_cost + 1e-9 < best_cost or (
                    abs(cand_cost - best_cost) <= 1e-9
                    and best_actions is not None
                    and len(src_actions) + len(rots) + 1 < len(best_actions)
                ):
                    best_cost = cand_cost
                    reorient_steps: list[RobotAction] = [
                        ReorientAction(
                            rotation=rot,
                            description=ROTATION_DESCRIPTIONS[rot],
                            cost=costs[rot],
                        )
                        for rot in rots
                    ]
                    best_actions = [*src_actions, *reorient_steps, turn_action]
            if best_actions is not None:
                next_dp[dst] = (best_cost, best_actions)

        if not next_dp:
            raise ValueError(
                f"Cannot reach face {face!r} with allowed reorientations {list(costs)}"
            )
        dp = next_dp

    final_ori, (min_cost, final_actions) = min(
        dp.items(), key=lambda item: (item[1][0], len(item[1][1]))
    )
    return CompiledPlan(
        logical_moves=tuple(move_list),
        actions=tuple(final_actions),
        initial_orientation=initial_orientation,
        final_orientation=final_ori,
        total_reorientation_cost=min_cost,
    )


def simulate_compiled_plan(
    initial_facelets: str,
    plan: CompiledPlan,
) -> CubeState:
    """Execute a CompiledPlan step-by-step on a virtual CubeState."""
    state = CubeState(
        facelets=initial_facelets,
        orientation=plan.initial_orientation,
    )
    for action in plan.actions:
        if isinstance(action, ReorientAction):
            state.apply_reorientation(action.rotation)
        else:
            state.apply_physical_top_turn(action.top_move)
    return state
