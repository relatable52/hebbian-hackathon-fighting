"""Command-line entry point for cube_vision (Phase 1 & Phase 2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cube_vision.cube_model import SOLVED_FACELETS, apply_moves
from cube_vision.scanner import (
    generate_sample_photo_set,
    render_debug_sheet,
    scan_photo_directory,
)
from cube_vision.solver import (
    ReorientAction,
    compile_for_single_arm,
    simulate_compiled_plan,
    solve_cube,
)


def _plan_to_json_dict(plan) -> dict:
    return {
        "logical_moves": list(plan.logical_moves),
        "num_turns": plan.num_turns,
        "num_reorientations": plan.num_reorientations,
        "total_reorientation_cost": plan.total_reorientation_cost,
        "actions": [
            (
                {
                    "kind": "reorient",
                    "rotation": a.rotation,
                    "description": a.description,
                    "cost": a.cost,
                }
                if isinstance(a, ReorientAction)
                else {
                    "kind": "turn_top",
                    "logical_move": a.logical_move,
                    "top_move": a.top_move,
                    "yaw_deg": a.yaw_deg,
                }
            )
            for a in plan.actions
        ],
    }


def _cmd_solve_string(args: argparse.Namespace) -> int:
    facelets = args.facelets.strip().upper()
    solution = solve_cube(facelets)
    plan = compile_for_single_arm(
        solution,
        flip_cost=args.flip_cost,
        yaw_cost=args.yaw_cost,
        allow_z_roll=not args.no_z_roll,
        allow_double_rotations=not args.no_double_rot,
    )
    final = simulate_compiled_plan(facelets, plan)
    if not final.is_solved():
        print("ERROR: Compiled plan failed internal verification!", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"facelets": facelets, **_plan_to_json_dict(plan)}, indent=2))
    else:
        print(plan.format_summary())
    return 0


def _cmd_solve_photos(args: argparse.Namespace) -> int:
    scan = scan_photo_directory(
        args.photo_dir,
        mode=args.mode,
        roi_config_path=args.roi_config,
        roi_margin=args.roi_margin,
        k_l=args.k_l,
        auto_repair_parity=not args.no_repair,
        infer_faces=args.infer_faces,
        auto_orient=args.auto_orient,
    )
    res = scan.resolution
    solution: list[str] | None = None
    plan = None

    if res.valid:
        solution = solve_cube(res.facelets)
        plan = compile_for_single_arm(
            solution,
            flip_cost=args.flip_cost,
            yaw_cost=args.yaw_cost,
            allow_z_roll=not args.no_z_roll,
            allow_double_rotations=not args.no_double_rot,
        )
        final = simulate_compiled_plan(res.facelets, plan)
        if not final.is_solved():
            print("ERROR: Compiled plan failed internal verification!", file=sys.stderr)
            return 1

    if args.debug_out is not None:
        render_debug_sheet(
            scan,
            solution_moves=solution,
            output_path=args.debug_out,
        )

    if args.json:
        payload = {
            "facelets": res.facelets,
            "valid": res.valid,
            "validation_message": res.validation_message,
            "repaired": res.repaired,
            "mean_delta_e": res.mean_delta_e,
            "max_delta_e": res.max_delta_e,
            "center_color_names": res.center_color_names,
            "inferred_sources": scan.inferred_sources,
            "applied_rotations_cw": scan.applied_rotations_cw,
            "warnings": list(scan.warnings),
            "plan": _plan_to_json_dict(plan) if plan is not None else None,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Scanned photos from: {args.photo_dir} (mode={args.mode})")
        if scan.inferred_sources is not None:
            print(f"Inferred faces: {scan.inferred_sources}")
        if scan.applied_rotations_cw is not None:
            rotated_only = {
                f: {1: "90 deg CW", 2: "180 deg", 3: "90 deg CCW"}[k]
                for f, k in scan.applied_rotations_cw.items()
                if k != 0
            }
            print(f"Auto-oriented faces: {rotated_only or 'none (all upright)'}")
        print(f"Centers: {res.center_color_names}")
        print(
            f"Color fit: mean dE00={res.mean_delta_e:.2f}, "
            f"max dE00={res.max_delta_e:.2f}, repaired={res.repaired}"
        )
        print(f"Facelets: {res.facelets}")
        for w in scan.warnings:
            print(f"Warning: {w}")
        if args.debug_out is not None:
            print(f"Debug sheet written to: {args.debug_out}")
        if plan is not None:
            print()
            print(plan.format_summary())
        else:
            print(f"\nERROR: Invalid cube state: {res.validation_message}", file=sys.stderr)
            return 1
    return 0


def _cmd_make_sample_photos(args: argparse.Namespace) -> int:
    facelets = (
        apply_moves(SOLVED_FACELETS, args.scramble)
        if args.scramble
        else SOLVED_FACELETS
    )
    out = generate_sample_photo_set(
        facelets,
        args.out_dir,
        realistic=not args.clean,
        seed=args.seed,
        scramble=args.scramble,
    )
    print(f"Generated 6 sample face photos in: {out}")
    print(f"Scramble: {args.scramble or '(solved)'}")
    print(f"Ground-truth facelets: {facelets}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cube-vision",
        description="Rubik's cube photo scanner, color resolver, solver, and single-arm move compiler.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # solve-string
    p_str = sub.add_parser(
        "solve-string", help="Solve a 54-char Kociemba string and compile single-arm moves."
    )
    p_str.add_argument("facelets", help="54-character facelet string (U, R, F, D, L, B).")
    p_str.add_argument("--flip-cost", type=float, default=2.0)
    p_str.add_argument("--yaw-cost", type=float, default=1.0)
    p_str.add_argument(
        "--no-z-roll",
        action="store_true",
        help="Disallow z/z'/z2 rolls (use only x flips and y yaws).",
    )
    p_str.add_argument(
        "--no-double-rot",
        action="store_true",
        help="Disallow 180-degree whole-cube rotations (decompose into 90-deg steps).",
    )
    p_str.add_argument("--json", action="store_true", help="Output JSON.")
    p_str.set_defaults(func=_cmd_solve_string)

    # solve-photos
    p_ph = sub.add_parser(
        "solve-photos",
        help="Scan 6 face photos (U, R, F, D, L, B), resolve colors, solve, and compile.",
    )
    p_ph.add_argument("photo_dir", type=Path, help="Folder containing U, R, F, D, L, B photos.")
    p_ph.add_argument(
        "--mode",
        choices=("auto", "roi", "full"),
        default="auto",
        help="Face extraction mode (default: auto).",
    )
    p_ph.add_argument(
        "--roi-config",
        type=Path,
        default=None,
        help="Optional JSON file with normalized 4-corner ROIs.",
    )
    p_ph.add_argument(
        "--roi-margin",
        type=float,
        default=0.15,
        help="Margin fraction for centered ROI mode/fallback (default: 0.15).",
    )
    p_ph.add_argument(
        "--k-l",
        type=float,
        default=1.5,
        help="CIEDE2000 lightness weighting factor (default: 1.5).",
    )
    p_ph.add_argument(
        "--infer-faces",
        action="store_true",
        help=(
            "Accept any 6 image filenames and infer U/R/F/D/L/B from center colors "
            "(assumes standard Western scheme: U=white, R=red, F=green, D=yellow, L=orange, B=blue)."
        ),
    )
    p_ph.add_argument(
        "--auto-orient",
        action="store_true",
        help="Search all 4^6 = 4,096 face rotations to automatically correct rotated photos.",
    )
    p_ph.add_argument(
        "--no-repair",
        action="store_true",
        help="Disable automatic minimum-cost parity repair.",
    )
    p_ph.add_argument(
        "--debug-out",
        type=Path,
        default=None,
        help="Optional path to save annotated debug PNG.",
    )
    p_ph.add_argument("--flip-cost", type=float, default=2.0)
    p_ph.add_argument("--yaw-cost", type=float, default=1.0)
    p_ph.add_argument("--no-z-roll", action="store_true")
    p_ph.add_argument("--no-double-rot", action="store_true")
    p_ph.add_argument("--json", action="store_true", help="Output JSON.")
    p_ph.set_defaults(func=_cmd_solve_photos)

    # make-sample-photos
    p_gen = sub.add_parser(
        "make-sample-photos",
        help="Generate 6 synthetic face photos for testing the scanner and solver.",
    )
    p_gen.add_argument("out_dir", type=Path, help="Output folder for U.png .. B.png.")
    p_gen.add_argument(
        "--scramble",
        type=str,
        default="R U R' U' F2 D L' B2 U2 R' F",
        help="Singmaster scramble moves to apply before rendering.",
    )
    p_gen.add_argument(
        "--clean",
        action="store_true",
        help="Render flat cropped faces with no perspective tilt or lighting perturbations.",
    )
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.set_defaults(func=_cmd_make_sample_photos)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
