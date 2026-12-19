"""Tests for CIEDE2000 color resolver, photo face scanner, debug output, and CLI."""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import pytest
from cube_vision.cli import main as cli_main
from cube_vision.color_resolver import resolve_colors
from cube_vision.cube_model import (
    CENTER_INDICES,
    SOLVED_FACELETS,
    apply_moves,
)
from cube_vision.scanner import (
    STANDARD_FACE_RGB,
    generate_sample_photo_set,
    render_debug_sheet,
    scan_photo_directory,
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


def _random_scramble(seed: int, length: int = 18) -> list[str]:
    rng = random.Random(seed)
    moves: list[str] = []
    last_face = ""
    for _ in range(length):
        m = rng.choice([x for x in ALL_FACE_MOVES if x[0] != last_face])
        moves.append(m)
        last_face = m[0]
    return moves


def test_color_resolver_handles_lighting_and_warm_cast() -> None:
    """Verify CIEDE2000 + Hungarian assignment handles strong warm indoor light & noise."""
    scramble = _random_scramble(seed=101, length=20)
    gt_facelets = apply_moves(SOLVED_FACELETS, scramble)

    rng = np.random.default_rng(101)
    # Warm indoor lighting cast (boosts red, dims blue) + per-sticker brightness & noise
    warm_gain = np.array([1.05, 0.92, 0.72], dtype=np.float64)
    rgbs = np.zeros((54, 3), dtype=np.float64)
    for idx, ch in enumerate(gt_facelets):
        base = np.array(STANDARD_FACE_RGB[ch], dtype=np.float64)
        brightness = rng.uniform(0.78, 1.15)
        noise = rng.normal(0.0, 6.0, size=3)
        rgbs[idx] = np.clip(base * warm_gain * brightness + noise, 0, 255)

    res = resolve_colors(rgbs)
    assert res.valid
    assert res.facelets == gt_facelets


def test_color_resolver_repairs_borderline_edge_flip() -> None:
    """If one edge's two stickers are noisy/ambiguous, parity repair recovers ground truth."""
    gt_facelets = apply_moves(SOLVED_FACELETS, "R U F' L2 D B'")
    rgbs = np.array([STANDARD_FACE_RGB[ch] for ch in gt_facelets], dtype=np.float64)

    # Make the UF edge (indices 7 and 19) slightly closer to flipped than unflipped
    c_a = rgbs[7].copy()
    c_b = rgbs[19].copy()
    rgbs[7] = 0.45 * c_a + 0.55 * c_b
    rgbs[19] = 0.55 * c_a + 0.45 * c_b

    unrepaired = resolve_colors(rgbs, auto_repair_parity=False)
    assert not unrepaired.valid

    repaired = resolve_colors(rgbs, auto_repair_parity=True)
    assert repaired.valid
    assert repaired.repaired
    assert repaired.facelets == gt_facelets


def test_color_resolver_works_in_arbitrary_cube_orientation() -> None:
    """Holding the cube with Yellow on U and Blue on F should still resolve identically."""
    # Rotate colors so Yellow=U, Orange=R, Blue=F, White=D, Red=L, Green=B
    rotated_palette = {
        "U": STANDARD_FACE_RGB["D"],
        "R": STANDARD_FACE_RGB["L"],
        "F": STANDARD_FACE_RGB["B"],
        "D": STANDARD_FACE_RGB["U"],
        "L": STANDARD_FACE_RGB["R"],
        "B": STANDARD_FACE_RGB["F"],
    }
    gt_facelets = apply_moves(SOLVED_FACELETS, "F R U' B2 L D'")
    rgbs = np.array([rotated_palette[ch] for ch in gt_facelets], dtype=np.float64)
    res = resolve_colors(rgbs)
    assert res.valid
    assert res.facelets == gt_facelets
    assert res.center_color_names["U"] == "yellow"
    assert res.center_color_names["F"] == "blue"
    assert res.center_color_names["D"] == "white"


@pytest.mark.parametrize("seed", [7, 19, 42, 73])
def test_realistic_synthetic_photos_end_to_end(tmp_path: Path, seed: int) -> None:
    """Full Phase 1+2 pipeline: realistic tilted/lit photos -> auto scan -> solve -> compile -> replay."""
    scramble = _random_scramble(seed=seed, length=18)
    gt_facelets = apply_moves(SOLVED_FACELETS, scramble)

    photo_dir = tmp_path / f"photos_{seed}"
    generate_sample_photo_set(
        gt_facelets,
        photo_dir,
        realistic=True,
        seed=seed,
        scramble=" ".join(scramble),
    )

    scan = scan_photo_directory(photo_dir, mode="auto")
    assert scan.resolution.valid, scan.resolution.validation_message
    assert scan.resolution.facelets == gt_facelets
    assert scan.resolution.mean_delta_e < 12.0

    solution = solve_cube(scan.resolution.facelets)
    plan = compile_for_single_arm(solution)
    final_state = simulate_compiled_plan(gt_facelets, plan)
    assert final_state.is_solved()

    debug_path = tmp_path / f"debug_{seed}.png"
    sheet = render_debug_sheet(scan, solution_moves=solution, output_path=debug_path)
    assert debug_path.is_file()
    assert sheet.shape[0] > 400 and sheet.shape[1] > 700


def test_roi_json_config_mode(tmp_path: Path) -> None:
    """Verify explicit normalized roi.json works cleanly in mode='roi'."""
    gt_facelets = apply_moves(SOLVED_FACELETS, "U R2 F' D L")
    photo_dir = tmp_path / "clean_roi"
    generate_sample_photo_set(gt_facelets, photo_dir, realistic=False, seed=1)

    # Embed each clean 360x360 face at a known offset inside a 600x600 frame
    for face in ("U", "R", "F", "D", "L", "B"):
        img = cv2.imread(str(photo_dir / f"{face}.png"))
        assert img is not None
        frame = np.full((600, 600, 3), 90, dtype=np.uint8)
        frame[120:480, 120:480] = img
        cv2.imwrite(str(photo_dir / f"{face}.png"), frame)

    roi_cfg = {
        "default": [
            [120 / 600, 120 / 600],
            [480 / 600, 120 / 600],
            [480 / 600, 480 / 600],
            [120 / 600, 480 / 600],
        ]
    }
    (photo_dir / "roi.json").write_text(json.dumps(roi_cfg), encoding="utf-8")

    scan = scan_photo_directory(photo_dir, mode="roi")
    assert scan.resolution.valid
    assert scan.resolution.facelets == gt_facelets
    for face in ("U", "R", "F", "D", "L", "B"):
        assert scan.faces[face].method == "roi"
        assert scan.resolution.facelets[CENTER_INDICES[face]] == face


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    photo_dir = tmp_path / "cli_photos"
    debug_png = tmp_path / "cli_debug.png"

    rc1 = cli_main(
        [
            "make-sample-photos",
            str(photo_dir),
            "--scramble",
            "R U R' U' F2 D L'",
            "--seed",
            "11",
        ]
    )
    assert rc1 == 0
    _ = capsys.readouterr()

    rc2 = cli_main(
        [
            "solve-photos",
            str(photo_dir),
            "--mode",
            "auto",
            "--debug-out",
            str(debug_png),
            "--json",
        ]
    )
    assert rc2 == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["plan"]["num_turns"] > 0
    assert debug_png.is_file()


def test_infer_faces_from_unlabeled_filenames(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Arbitrary camera filenames (IMG_001.png .. IMG_006.png) should map cleanly via center colors."""
    scramble = "R U R' U' F2 D L' B2 U2 R' F"
    gt_facelets = apply_moves(SOLVED_FACELETS, scramble)

    labeled_dir = tmp_path / "labeled"
    generate_sample_photo_set(gt_facelets, labeled_dir, realistic=True, seed=55)

    # Copy to arbitrary shuffled camera-style filenames
    unlabeled_dir = tmp_path / "camera_roll"
    unlabeled_dir.mkdir()
    shuffled_names = {
        "B": "IMG_1001.png",
        "U": "IMG_1002.png",
        "L": "IMG_1003.png",
        "F": "IMG_1004.png",
        "D": "IMG_1005.png",
        "R": "IMG_1006.png",
    }
    for face, new_name in shuffled_names.items():
        (unlabeled_dir / new_name).write_bytes((labeled_dir / f"{face}.png").read_bytes())

    debug_png = tmp_path / "inferred_debug.png"
    rc = cli_main(
        [
            "solve-photos",
            str(unlabeled_dir),
            "--infer-faces",
            "--mode",
            "auto",
            "--debug-out",
            str(debug_png),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["facelets"] == gt_facelets
    assert out["inferred_sources"] == shuffled_names
    assert debug_png.is_file()


def test_auto_orient_recovers_arbitrarily_rotated_faces(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rotating individual face photos by 90/180/270 deg should be auto-corrected."""
    scramble = "R U R' U' F2 D L' B2 U2 R' F"
    gt_facelets = apply_moves(SOLVED_FACELETS, scramble)

    raw_dir = tmp_path / "raw"
    generate_sample_photo_set(gt_facelets, raw_dir, realistic=True, seed=99)

    # Rotate 3 of the 6 photos by arbitrary 90-degree multiples
    applied_rot = {
        "U": cv2.ROTATE_90_CLOCKWISE,
        "D": cv2.ROTATE_180,
        "L": cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    rot_dir = tmp_path / "rotated"
    rot_dir.mkdir()
    for face in ("U", "R", "F", "D", "L", "B"):
        img = cv2.imread(str(raw_dir / f"{face}.png"))
        assert img is not None
        if face in applied_rot:
            img = cv2.rotate(img, applied_rot[face])
        cv2.imwrite(str(rot_dir / f"cam_{face}.png"), img)

    debug_png = tmp_path / "auto_orient_debug.png"
    rc = cli_main(
        [
            "solve-photos",
            str(rot_dir),
            "--infer-faces",
            "--auto-orient",
            "--mode",
            "auto",
            "--debug-out",
            str(debug_png),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["repaired"] is False
    assert out["facelets"] == gt_facelets
    # Expected inverse CW quarter-turns to undo applied_rot:
    # U was rotated +90 CW -> needs 3 (90 CCW); D was 180 -> needs 2; L was 90 CCW -> needs 1 (90 CW)
    assert out["applied_rotations_cw"] == {"U": 3, "R": 0, "F": 0, "D": 2, "L": 1, "B": 0}
    assert debug_png.is_file()


