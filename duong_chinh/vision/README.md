# `cube_vision` — Vision, Color Resolution, State Tracking & Single-Arm Move Compiler

Standalone Python package for developing Rubik's cube vision, state tracking,
Kociemba solving, and single-arm (`U`-turn + reorientation) move compilation
side-by-side with the SO-101 motion work.

## Setup

From `duong_chinh/vision/`:

```sh
uv sync --python 3.14 --python-preference only-managed
```

## Quick Start

### 1. Generate synthetic test photos and solve them end-to-end

```sh
uv run python -m cube_vision make-sample-photos sample_photos --scramble "R U R' U' F2 D L' B2 U2 R' F"
uv run python -m cube_vision solve-photos sample_photos --mode auto --debug-out debug_out/sample_debug.png
```

### 2. Test with your own 6 cube photos

Put 6 photos named `U`, `R`, `F`, `D`, `L`, `B` (`.jpg`, `.jpeg`, `.png`, `.webp`, or `.bmp`) in a folder using the standard unfolded cube net orientation:

| Photo | Face | Hold cube so this edge is at the **top** of the photo |
| --- | --- | --- |
| `U.jpg` | Up (top) | `B` at top, `F` at bottom, `R` at right |
| `F.jpg` | Front | `U` at top, `R` at right |
| `R.jpg` | Right | `U` at top, `F` at left, `B` at right |
| `B.jpg` | Back | `U` at top, `R` at left, `L` at right |
| `L.jpg` | Left | `U` at top, `B` at left, `F` at right |
| `D.jpg` | Down (bottom) | `F` at top, `B` at bottom, `R` at right |

Then run:

```sh
uv run python -m cube_vision solve-photos /path/to/your/photos --mode auto --debug-out debug_out/my_cube.png
```

Or skip renaming AND skip worrying about individual face rotation on a standard Western cube (`U`=White, `R`=Red, `F`=Green, `D`=Yellow, `L`=Orange, `B`=Blue)—put any 6 face photos in a folder and pass `--infer-faces --auto-orient`:

```sh
uv run python -m cube_vision solve-photos /path/to/your/photos --infer-faces --auto-orient --mode auto --debug-out debug_out/my_cube.png
```

Tips:
- Always open `--debug-out` to confirm the 3×3 sampling boxes landed inside each sticker and the 2D net matches your physical cube.
- If a busy background confuses `--mode auto`, use `--mode roi` (centered square guide, or place a `roi.json` file in the photo folder with normalized 4-corner coordinates) or crop each photo tightly to the face and pass `--mode full`.
- If the SO-101 arm only tips along front/back (`x`/`x'`) plus yaw (`y`/`y'`), pass `--no-z-roll` (and optionally `--no-double-rot`) to compile strictly into those primitives.

### 3. Run unit tests

```sh
uv run pytest -v
```
