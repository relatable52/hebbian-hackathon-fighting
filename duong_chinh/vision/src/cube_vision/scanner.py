"""Photo-based 3x3x3 face extraction, sticker RGB sampling, debug rendering, and synthetic test generator.

Photo folder convention:
    Place 6 images named U, R, F, D, L, B (case-insensitive, .png/.jpg/.jpeg/.webp/.bmp)
    in a folder, oriented according to the standard unfolded Rubik's cube net:
        - U: F at bottom, R at right
        - R: U at top, F at left
        - F: U at top, R at right
        - D: F at top, R at right
        - L: U at top, F at right
        - B: U at top, R at left
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from cube_vision.color_resolver import (
    FACE_ROT_CW_PERMS,
    NAMED_REFERENCE_RGBS,
    ColorResolutionResult,
    ciede2000,
    resolve_colors,
    resolve_colors_auto_orient,
    rgb_to_lab,
)
from cube_vision.cube_model import FACES

ScanMode = Literal["auto", "roi", "full"]
SUPPORTED_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

# Standard Western color scheme used by the synthetic photo generator (RGB).
STANDARD_FACE_RGB: dict[str, tuple[int, int, int]] = {
    "U": (242, 242, 242),  # White
    "R": (196, 30, 58),    # Red
    "F": (0, 158, 96),     # Green
    "D": (255, 213, 0),    # Yellow
    "L": (255, 88, 0),     # Orange
    "B": (0, 81, 186),     # Blue
}


@dataclass(frozen=True)
class FaceExtraction:
    """Result of extracting and sampling one 3x3 face from an input image."""

    face: str
    warped_bgr: np.ndarray  # (size, size, 3) uint8
    sticker_rgbs: np.ndarray  # (9, 3) float64 in [0, 255]
    quad_px: np.ndarray  # (4, 2) float32 corners in original image (TL, TR, BR, BL)
    method: str  # "full", "roi", "auto_quad", "auto_stickers", or "fallback_roi"


@dataclass(frozen=True)
class CubeScanResult:
    """End-to-end scan result for all 6 faces of a cube."""

    faces: dict[str, FaceExtraction]
    sticker_rgbs: np.ndarray  # (54, 3) float64
    resolution: ColorResolutionResult
    warnings: tuple[str, ...]
    inferred_sources: dict[str, str] | None = None
    applied_rotations_cw: dict[str, int] | None = None


def order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 2D points as (top-left, top-right, bottom-right, bottom-left)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(4)
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmin(diff))]
    bl = pts[int(np.argmax(diff))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _centered_square_quad(h: int, w: int, margin: float = 0.15) -> np.ndarray:
    side = min(h, w) * (1.0 - 2.0 * margin)
    cx, cy = w * 0.5, h * 0.5
    half = side * 0.5
    return np.array(
        [
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ],
        dtype=np.float32,
    )


def _warp_quad(image_bgr: np.ndarray, quad_px: np.ndarray, size: int) -> np.ndarray:
    src = order_quad_corners(quad_px)
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image_bgr, matrix, (size, size), flags=cv2.INTER_LINEAR)


def _quad_quality_score(quad: np.ndarray, img_h: int, img_w: int) -> float:
    """Score a candidate cube-face quadrilateral (higher is better; <=0 rejects)."""
    ordered = order_quad_corners(quad)
    area = float(cv2.contourArea(ordered))
    img_area = float(img_h * img_w)
    area_ratio = area / max(img_area, 1.0)
    if area_ratio < 0.06 or area_ratio > 0.96:
        return -1.0

    # Side lengths and squareness
    edges = [
        float(np.linalg.norm(ordered[(i + 1) % 4] - ordered[i])) for i in range(4)
    ]
    min_e, max_e = min(edges), max(edges)
    if min_e < 20.0:
        return -1.0
    squareness = min_e / max_e
    if squareness < 0.55:
        return -1.0

    # Check interior angles are reasonably close to 90 degrees
    cos_pen = 0.0
    for i in range(4):
        v1 = ordered[(i - 1) % 4] - ordered[i]
        v2 = ordered[(i + 1) % 4] - ordered[i]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        cos_a = abs(float(np.dot(v1, v2)) / denom)
        if cos_a > 0.45:  # more than ~27 deg off right angle
            return -1.0
        cos_pen += cos_a

    # Prefer centered, square, moderately large quads
    center = ordered.mean(axis=0)
    dist_from_center = float(
        np.hypot((center[0] - img_w * 0.5) / img_w, (center[1] - img_h * 0.5) / img_h)
    )
    return squareness * 2.0 + min(area_ratio, 0.7) - 0.5 * cos_pen - 0.6 * dist_from_center


def _estimate_grid_angle_rad(
    labels: np.ndarray,
    tile_ids: list[int],
) -> float:
    """Estimate dominant tile grid in-plane tilt angle in [-pi/4, pi/4]."""
    angles: list[float] = []
    for label_id in tile_ids:
        mask = (labels == label_id).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        rect = cv2.minAreaRect(contours[0])
        ang = float(rect[2])  # degrees
        # Fold angle into [-45, 45) since squares have 90-degree symmetry
        ang = ((ang + 45.0) % 90.0) - 45.0
        angles.append(ang)
    if not angles:
        return 0.0
    return float(np.radians(np.median(angles)))


def _detect_tile_lattice_quad(small_bgr: np.ndarray) -> np.ndarray | None:
    """Detect a 3x3 cube face (stickered or stickerless) by fitting a tile-center homography.

    Uses multi-channel BGR + Lab edge detection to isolate the individual rounded square
    tiles, clusters 6-9 size-consistent tiles into a 3x3 lattice, and projects the canonical
    face corners (0..3, 0..3) through the fitted homography to handle perspective tilt and
    1-3 missing edge/corner tiles (e.g. white tiles blending into a white fixture/desk).
    """
    sh, sw = small_bgr.shape[:2]
    blur = cv2.GaussianBlur(small_bgr, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)

    edges = np.zeros((sh, sw), dtype=np.uint8)
    for ch in (*cv2.split(blur), *cv2.split(lab)):
        edges = cv2.bitwise_or(edges, cv2.Canny(ch, 35, 100))

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    inv = cv2.bitwise_not(cv2.dilate(edges, k, iterations=1))
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(inv)

    img_area = float(sh * sw)
    # Candidate tuple: (cx, cy, size, area, label_id)
    cands: list[tuple[float, float, float, float, int]] = []
    for i in range(1, num_labels):
        _x, _y, bw, bh, area = stats[i]
        if area < img_area * 0.006 or area > img_area * 0.15:
            continue
        aspect = min(bw, bh) / max(bw, bh)
        fill = area / max(bw * bh, 1)
        if aspect > 0.65 and fill > 0.58:
            cands.append((float(centroids[i][0]), float(centroids[i][1]), 0.5 * (bw + bh), float(area), i))

    if len(cands) < 6:
        return None

    # Find largest size-consistent spatial cluster of tiles (allows perspective foreshortening)
    best_cluster: list[tuple[float, float, float, float, int]] = []
    for cx, cy, sz, _, _ in cands:
        cluster = [
            t
            for t in cands
            if 0.55 * sz <= t[2] <= 1.65 * sz
            and float(np.hypot(t[0] - cx, t[1] - cy)) <= 3.3 * sz
        ]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster

    if len(best_cluster) < 6:
        return None
    if len(best_cluster) > 9:
        med_sz = float(np.median([t[2] for t in best_cluster]))
        med_cx = float(np.median([t[0] for t in best_cluster]))
        med_cy = float(np.median([t[1] for t in best_cluster]))
        best_cluster = sorted(
            best_cluster,
            key=lambda t: (
                abs(t[2] - med_sz) / max(med_sz, 1.0)
                + 0.3 * float(np.hypot(t[0] - med_cx, t[1] - med_cy)) / max(med_sz, 1.0)
            ),
        )[:9]

    # Rotate centroids into grid-aligned frame (u, v) to group rows/cols cleanly even under tilt
    theta = _estimate_grid_angle_rad(labels, [t[4] for t in best_cluster])
    cos_t, sin_t = float(np.cos(-theta)), float(np.sin(-theta))
    pivot_x = float(np.mean([t[0] for t in best_cluster]))
    pivot_y = float(np.mean([t[1] for t in best_cluster]))

    # (u, v, orig_cx, orig_cy, sz)
    aligned = [
        (
            (t[0] - pivot_x) * cos_t - (t[1] - pivot_y) * sin_t,
            (t[0] - pivot_x) * sin_t + (t[1] - pivot_y) * cos_t,
            t[0],
            t[1],
            t[2],
        )
        for t in best_cluster
    ]

    med_sz = float(np.median([t[4] for t in aligned]))
    by_v = sorted(aligned, key=lambda t: t[1])
    rows: list[list[tuple[float, float, float, float, float]]] = [[by_v[0]]]
    for item in by_v[1:]:
        if item[1] - rows[-1][-1][1] > 0.5 * med_sz:
            rows.append([item])
        else:
            rows[-1].append(item)

    if len(rows) != 3:
        return None
    rows = [sorted(r, key=lambda t: t[0]) for r in rows]
    if any(len(r) > 3 for r in rows):
        return None

    full_rows = [r for r in rows if len(r) == 3]
    if not full_rows:
        return None
    col_u = np.mean([[t[0] for t in r] for r in full_rows], axis=0)

    src_pts: list[list[float]] = []
    dst_pts: list[list[float]] = []
    for r_idx, row in enumerate(rows):
        if len(row) == 3:
            cols = [0, 1, 2]
        elif len(row) == 2:
            pairs = ((0, 1), (0, 2), (1, 2))
            cols = list(
                min(
                    pairs,
                    key=lambda pr: abs(row[0][0] - col_u[pr[0]])
                    + abs(row[1][0] - col_u[pr[1]]),
                )
            )
        else:
            c_idx = int(np.argmin(np.abs(col_u - row[0][0])))
            cols = [c_idx]
        for c_idx, item in zip(cols, row, strict=True):
            src_pts.append([c_idx + 0.5, r_idx + 0.5])
            dst_pts.append([item[2], item[3]])

    if len(src_pts) < 6:
        return None

    homography, _ = cv2.findHomography(
        np.array(src_pts, dtype=np.float32),
        np.array(dst_pts, dtype=np.float32),
        method=0,
    )
    if homography is None:
        return None

    canonical_corners = np.array(
        [[[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]]], dtype=np.float32
    )
    projected = cv2.perspectiveTransform(canonical_corners, homography)[0]
    quad = order_quad_corners(projected)
    if _quad_quality_score(quad, sh, sw) <= 0.35:
        return None
    return quad


def _detect_face_quad_auto(image_bgr: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Attempt automatic cube-face quad detection (stickerless tile-lattice + outer quad)."""
    h, w = image_bgr.shape[:2]
    scale = min(1.0, 600.0 / max(h, w))
    small = (
        cv2.resize(
            image_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
        if scale < 1.0
        else image_bgr
    )
    sh, sw = small.shape[:2]

    # Strategy 1: 3x3 tile-lattice homography (handles both stickerless & stickered cubes)
    lattice_quad = _detect_tile_lattice_quad(small)
    if lattice_quad is not None:
        return order_quad_corners(lattice_quad / scale), "auto_tiles"

    # Strategy 2: Strong outer quadrilateral contour (classic black-frame cubes)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges_canny = cv2.Canny(blurred, 35, 110)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges_closed = cv2.morphologyEx(edges_canny, cv2.MORPH_CLOSE, kernel, iterations=2)

    thresh_adapt = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 5
    )
    thresh_closed = cv2.morphologyEx(thresh_adapt, cv2.MORPH_CLOSE, kernel, iterations=1)

    best_quad: np.ndarray | None = None
    best_score = -1.0

    for mask in (edges_closed, thresh_closed):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            peri = cv2.arcLength(cnt, True)
            if peri < 0.25 * min(sh, sw):
                continue
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = approx.reshape(4, 2).astype(np.float32)
                score = _quad_quality_score(quad, sh, sw)
                if score > best_score:
                    best_score = score
                    best_quad = order_quad_corners(quad)

    if best_quad is not None and best_score > 1.0:
        return order_quad_corners(best_quad / scale), "auto_quad"

    # Strategy 3: Fallback sticker contour bounding rectangle
    sticker_boxes: list[tuple[np.ndarray, float]] = []
    contours, _ = cv2.findContours(edges_canny, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(sh * sw)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.004 or area > img_area * 0.12:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.05 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            if rw > 8 and rh > 8 and min(rw, rh) / max(rw, rh) > 0.65:
                sticker_boxes.append((cv2.boxPoints(rect), area))

    if len(sticker_boxes) >= 5:
        median_area = float(np.median([a for _, a in sticker_boxes]))
        kept = [
            pts
            for pts, area in sticker_boxes
            if 0.45 * median_area <= area <= 2.0 * median_area
        ]
        if len(kept) >= 5:
            all_pts = np.vstack(kept).astype(np.float32)
            rect = cv2.minAreaRect(all_pts)
            (cx, cy), (rw, rh), angle = rect
            expanded = ((cx, cy), (rw * 1.05, rh * 1.05), angle)
            quad = order_quad_corners(cv2.boxPoints(expanded))
            if _quad_quality_score(quad, sh, sw) > 0.5:
                return order_quad_corners(quad / scale), "auto_stickers"

    return None, "fallback_roi"


def sample_face_grid_rgb(
    warped_bgr: np.ndarray,
    *,
    inner_fraction: float = 0.42,
    trim_fraction: float = 0.12,
) -> np.ndarray:
    """Sample 9 robust RGB values (row-major) from a top-down square face crop.

    Samples only the inner portion of each cell (avoiding borders/bevels) and trims
    extreme dark/bright luminance tails (glare/shadows) before taking the median RGB.
    """
    h, w = warped_bgr.shape[:2]
    rgb_img = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
    samples = np.zeros((9, 3), dtype=np.float64)

    cell_h = h / 3.0
    cell_w = w / 3.0
    pad_y = cell_h * (1.0 - inner_fraction) * 0.5
    pad_x = cell_w * (1.0 - inner_fraction) * 0.5

    for r in range(3):
        for c in range(3):
            y0 = max(0, round(r * cell_h + pad_y))
            y1 = min(h, max(y0 + 1, round((r + 1) * cell_h - pad_y)))
            x0 = max(0, round(c * cell_w + pad_x))
            x1 = min(w, max(x0 + 1, round((c + 1) * cell_w - pad_x)))
            patch = rgb_img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)

            if len(patch) >= 16 and trim_fraction > 0.0:
                lum = 0.299 * patch[:, 0] + 0.587 * patch[:, 1] + 0.114 * patch[:, 2]
                order = np.argsort(lum)
                k = int(len(order) * trim_fraction)
                if len(order) - 2 * k >= 4:
                    patch = patch[order[k : len(order) - k]]

            samples[r * 3 + c] = np.median(patch, axis=0)

    return samples


def extract_face(
    face: str,
    image_bgr: np.ndarray,
    *,
    mode: ScanMode = "auto",
    roi_quad_norm: np.ndarray | list[list[float]] | None = None,
    roi_margin: float = 0.15,
    warp_size: int = 300,
) -> FaceExtraction:
    """Extract a 3x3 face crop and sample its 9 RGB sticker values."""
    h, w = image_bgr.shape[:2]

    if mode == "full":
        quad_px = np.array(
            [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
        )
        warped = cv2.resize(
            image_bgr, (warp_size, warp_size), interpolation=cv2.INTER_AREA
        )
        method = "full"
    elif mode == "roi":
        if roi_quad_norm is not None:
            pts = np.asarray(roi_quad_norm, dtype=np.float32).reshape(4, 2)
            quad_px = order_quad_corners(
                np.column_stack([pts[:, 0] * w, pts[:, 1] * h])
            )
        else:
            quad_px = _centered_square_quad(h, w, margin=roi_margin)
        warped = _warp_quad(image_bgr, quad_px, warp_size)
        method = "roi"
    elif mode == "auto":
        detected, method = _detect_face_quad_auto(image_bgr)
        if detected is not None:
            quad_px = detected
        else:
            quad_px = _centered_square_quad(h, w, margin=roi_margin)
        warped = _warp_quad(image_bgr, quad_px, warp_size)
    else:
        raise ValueError(f"Unsupported scan mode: {mode!r}")

    sticker_rgbs = sample_face_grid_rgb(warped)
    return FaceExtraction(
        face=face,
        warped_bgr=warped,
        sticker_rgbs=sticker_rgbs,
        quad_px=quad_px,
        method=method,
    )


def load_face_photos(photo_dir: Path | str) -> dict[str, np.ndarray]:
    """Load 6 face photos named U, R, F, D, L, B (case-insensitive) from a directory."""
    root = Path(photo_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Photo directory not found: {root}")

    available: dict[str, Path] = {}
    for path in root.iterdir():
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTS:
            stem = path.stem.upper()
            if stem in FACES and stem not in available:
                available[stem] = path

    missing = [f for f in FACES if f not in available]
    if missing:
        raise FileNotFoundError(
            f"Missing face photo(s) {missing} in {root}. "
            f"Expected files named U, R, F, D, L, B with extensions {SUPPORTED_IMAGE_EXTS}."
        )

    images: dict[str, np.ndarray] = {}
    for face in FACES:
        img = cv2.imread(str(available[face]), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode image file: {available[face]}")
        images[face] = img
    return images


def load_roi_config(roi_path: Path | str) -> dict[str, list[list[float]]]:
    """Load optional normalized 4-point ROI config JSON.

    Accepts either:
      - {"default": [[x0, y0], [x1, y1], [x2, y2], [x3, y3]]}
      - {"U": [...], "R": [...], ...}
    where coordinates are normalized in [0, 1].
    """
    data = json.loads(Path(roi_path).read_text(encoding="utf-8"))
    rois: dict[str, list[list[float]]] = {}
    default_quad = data.get("default")
    for face in FACES:
        quad = data.get(face, default_quad)
        if quad is not None:
            rois[face] = quad
    return rois


def _rotate_image_cw(img: np.ndarray, k_cw: int) -> np.ndarray:
    k = k_cw % 4
    if k == 0:
        return img
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _finalize_scan(
    extractions: dict[str, FaceExtraction],
    warnings: list[str],
    *,
    k_l: float,
    auto_repair_parity: bool,
    auto_orient: bool,
    inferred_sources: dict[str, str] | None = None,
) -> CubeScanResult:
    sticker_rgbs = np.vstack([extractions[f].sticker_rgbs for f in FACES])
    applied_rotations_cw: dict[str, int] | None = None

    if auto_orient:
        orient_res = resolve_colors_auto_orient(
            sticker_rgbs, k_l=k_l, auto_repair_parity=auto_repair_parity
        )
        resolution = orient_res.resolution
        applied_rotations_cw = orient_res.rotations_cw
        if orient_res.ambiguous:
            warnings.append(
                f"Auto-orient found {orient_res.num_valid_unrepaired} distinct valid "
                f"rotations with similar color fit; verify debug image."
            )
        # Rotate extracted face crops and sticker RGBs to match the resolved orientation
        rotated_extractions: dict[str, FaceExtraction] = {}
        for face in FACES:
            ext = extractions[face]
            k_cw = applied_rotations_cw[face]
            if k_cw == 0:
                rotated_extractions[face] = ext
            else:
                perm = FACE_ROT_CW_PERMS[k_cw]
                rotated_extractions[face] = FaceExtraction(
                    face=ext.face,
                    warped_bgr=_rotate_image_cw(ext.warped_bgr, k_cw),
                    sticker_rgbs=ext.sticker_rgbs[list(perm)],
                    quad_px=ext.quad_px,
                    method=ext.method,
                )
        extractions = rotated_extractions
        sticker_rgbs = np.vstack([extractions[f].sticker_rgbs for f in FACES])
    else:
        resolution = resolve_colors(
            sticker_rgbs, k_l=k_l, auto_repair_parity=auto_repair_parity
        )

    if resolution.repaired:
        warnings.extend(resolution.repair_notes)

    return CubeScanResult(
        faces=extractions,
        sticker_rgbs=sticker_rgbs,
        resolution=resolution,
        warnings=tuple(warnings),
        inferred_sources=inferred_sources,
        applied_rotations_cw=applied_rotations_cw,
    )


def scan_cube_images(
    face_images_bgr: dict[str, np.ndarray],
    *,
    mode: ScanMode = "auto",
    roi_quads_norm: dict[str, list[list[float]]] | None = None,
    roi_margin: float = 0.15,
    k_l: float = 1.5,
    auto_repair_parity: bool = True,
    auto_orient: bool = False,
) -> CubeScanResult:
    """Scan all 6 face BGR images and resolve them into a validated cube state."""
    extractions: dict[str, FaceExtraction] = {}
    warnings: list[str] = []

    for face in FACES:
        if face not in face_images_bgr:
            raise ValueError(f"Missing BGR image for face {face!r}")
        roi_q = roi_quads_norm.get(face) if roi_quads_norm else None
        ext = extract_face(
            face,
            face_images_bgr[face],
            mode=mode,
            roi_quad_norm=roi_q,
            roi_margin=roi_margin,
        )
        extractions[face] = ext
        if ext.method == "fallback_roi":
            warnings.append(
                f"Face {face}: auto quad detection fell back to centered ROI; "
                f"verify alignment in debug image."
            )

    return _finalize_scan(
        extractions,
        warnings,
        k_l=k_l,
        auto_repair_parity=auto_repair_parity,
        auto_orient=auto_orient,
    )


def load_unlabeled_photos(photo_dir: Path | str) -> list[tuple[str, np.ndarray]]:
    """Load exactly 6 images (any filenames) from a directory, sorted by name."""
    root = Path(photo_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Photo directory not found: {root}")

    paths = sorted(
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )
    if len(paths) != 6:
        names = [p.name for p in paths]
        raise ValueError(
            f"Expected exactly 6 image files in {root} for --infer-faces, "
            f"found {len(paths)}: {names}"
        )

    loaded: list[tuple[str, np.ndarray]] = []
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode image file: {path}")
        loaded.append((path.name, img))
    return loaded


def infer_and_scan_cube_images(
    unlabeled_images_bgr: list[tuple[str, np.ndarray]],
    *,
    mode: ScanMode = "auto",
    default_roi_quad_norm: list[list[float]] | None = None,
    roi_margin: float = 0.15,
    k_l: float = 1.5,
    auto_repair_parity: bool = True,
    auto_orient: bool = False,
    center_palette_rgb: dict[str, tuple[int, int, int]] | None = None,
) -> CubeScanResult:
    """Extract 6 unlabeled face images, infer U/R/F/D/L/B from centers, and resolve colors.

    Matches the 6 observed center stickers globally (CIEDE2000 + Hungarian assignment)
    against the standard Western palette (U=white, R=red, F=green, D=yellow, L=orange, B=blue)
    or a custom `center_palette_rgb`.
    """
    if len(unlabeled_images_bgr) != 6:
        raise ValueError(
            f"Expected exactly 6 unlabeled face images, got {len(unlabeled_images_bgr)}"
        )

    palette = center_palette_rgb if center_palette_rgb is not None else STANDARD_FACE_RGB
    raw_extractions: list[tuple[str, FaceExtraction]] = []
    for label, img in unlabeled_images_bgr:
        ext = extract_face(
            label,
            img,
            mode=mode,
            roi_quad_norm=default_roi_quad_norm,
            roi_margin=roi_margin,
        )
        raw_extractions.append((label, ext))

    obs_centers_lab = rgb_to_lab(
        np.array([ext.sticker_rgbs[4] for _, ext in raw_extractions], dtype=np.float64)
    )
    ref_centers_lab = rgb_to_lab(
        np.array([palette[f] for f in FACES], dtype=np.float64)
    )
    cost = ciede2000(obs_centers_lab[:, None, :], ref_centers_lab[None, :, :], k_l=1.2)
    row_ind, col_ind = linear_sum_assignment(cost)

    extractions: dict[str, FaceExtraction] = {}
    inferred_sources: dict[str, str] = {}
    warnings: list[str] = []

    for img_idx, face_idx in zip(row_ind, col_ind, strict=True):
        face = FACES[face_idx]
        source_name, raw_ext = raw_extractions[img_idx]
        inferred_sources[face] = source_name
        extractions[face] = FaceExtraction(
            face=face,
            warped_bgr=raw_ext.warped_bgr,
            sticker_rgbs=raw_ext.sticker_rgbs,
            quad_px=raw_ext.quad_px,
            method=raw_ext.method,
        )
        if raw_ext.method == "fallback_roi":
            warnings.append(
                f"Face {face} ({source_name}): auto quad detection fell back to centered ROI; "
                f"verify alignment in debug image."
            )

    return _finalize_scan(
        extractions,
        warnings,
        k_l=k_l,
        auto_repair_parity=auto_repair_parity,
        auto_orient=auto_orient,
        inferred_sources=inferred_sources,
    )


def scan_photo_directory(
    photo_dir: Path | str,
    *,
    mode: ScanMode = "auto",
    roi_config_path: Path | str | None = None,
    roi_margin: float = 0.15,
    k_l: float = 1.5,
    auto_repair_parity: bool = True,
    infer_faces: bool = False,
    auto_orient: bool = False,
) -> CubeScanResult:
    """Load 6 face photos from a folder, extract stickers, and resolve colors.

    If `infer_faces=True`, accepts any 6 image filenames and infers U/R/F/D/L/B
    from each photo's center sticker color using the standard Western color scheme.
    If `auto_orient=True`, searches all 4^6 = 4,096 face rotations to automatically
    correct rotated face photos.
    """
    roi_quads: dict[str, list[list[float]]] | None = None
    if roi_config_path is not None:
        roi_quads = load_roi_config(roi_config_path)
    else:
        default_roi = Path(photo_dir) / "roi.json"
        if default_roi.is_file():
            roi_quads = load_roi_config(default_roi)

    if infer_faces:
        unlabeled = load_unlabeled_photos(photo_dir)
        default_quad = roi_quads.get("U") if roi_quads else None
        return infer_and_scan_cube_images(
            unlabeled,
            mode=mode,
            default_roi_quad_norm=default_quad,
            roi_margin=roi_margin,
            k_l=k_l,
            auto_repair_parity=auto_repair_parity,
            auto_orient=auto_orient,
        )

    images = load_face_photos(photo_dir)
    return scan_cube_images(
        images,
        mode=mode,
        roi_quads_norm=roi_quads,
        roi_margin=roi_margin,
        k_l=k_l,
        auto_repair_parity=auto_repair_parity,
        auto_orient=auto_orient,
    )


def _rgb_to_bgr_tuple(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    return (round(rgb[2]), round(rgb[1]), round(rgb[0]))


def _text_color_for_bg(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (20, 20, 20) if lum > 145 else (245, 245, 245)


def render_debug_sheet(
    scan: CubeScanResult,
    *,
    solution_moves: list[str] | None = None,
    output_path: Path | str | None = None,
) -> np.ndarray:
    """Render an annotated debug PNG showing the 6 scanned faces and 2D cube net."""
    tile = 180
    pad = 16
    top_h = tile + 60
    net_cell = 34
    net_w = net_cell * 12
    net_h = net_cell * 9
    canvas_w = max(6 * tile + 7 * pad, net_w + 360)
    canvas_h = top_h + net_h + 110

    canvas = np.full((canvas_h, canvas_w, 3), 28, dtype=np.uint8)

    # Top row: 6 warped face crops with sampling boxes + resolved face labels
    for f_idx, face in enumerate(FACES):
        ext = scan.faces[face]
        crop = cv2.resize(ext.warped_bgr, (tile, tile), interpolation=cv2.INTER_AREA)
        x0 = pad + f_idx * (tile + pad)
        y0 = 42
        canvas[y0 : y0 + tile, x0 : x0 + tile] = crop

        rot_tag = ""
        if scan.applied_rotations_cw and scan.applied_rotations_cw.get(face, 0):
            deg = {1: "+90CW", 2: "180", 3: "-90CCW"}[scan.applied_rotations_cw[face]]
            rot_tag = f" rot={deg}"
        title = f"{face} ({scan.resolution.center_color_names[face]}) [{ext.method}]{rot_tag}"
        cv2.putText(
            canvas,
            title,
            (x0, y0 - 18 if scan.inferred_sources else y0 - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38 if rot_tag else 0.42,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        if scan.inferred_sources and face in scan.inferred_sources:
            cv2.putText(
                canvas,
                f"src: {scan.inferred_sources[face][:22]}",
                (x0, y0 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (170, 200, 230),
                1,
                cv2.LINE_AA,
            )

        step = tile / 3.0
        for idx in range(9):
            r, c = divmod(idx, 3)
            cx = round(x0 + (c + 0.5) * step)
            cy = round(y0 + (r + 0.5) * step)
            box_half = round(step * 0.21)
            resolved_face = scan.resolution.facelets[f_idx * 9 + idx]
            cv2.rectangle(
                canvas,
                (cx - box_half, cy - box_half),
                (cx + box_half, cy + box_half),
                (20, 20, 20),
                2,
            )
            cv2.rectangle(
                canvas,
                (cx - box_half, cy - box_half),
                (cx + box_half, cy + box_half),
                (245, 245, 245),
                1,
            )
            label_rgb = scan.resolution.center_rgb[resolved_face]
            cv2.circle(canvas, (cx, cy), 10, _rgb_to_bgr_tuple(label_rgb), -1)
            cv2.circle(canvas, (cx, cy), 10, (20, 20, 20), 1)
            cv2.putText(
                canvas,
                resolved_face,
                (cx - 5, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                _text_color_for_bg(label_rgb),
                1,
                cv2.LINE_AA,
            )

    # Bottom-left: 2D unfolded cube net
    net_x0 = pad + 10
    net_y0 = top_h + 26
    net_positions = {
        "U": (1, 0),
        "L": (0, 1),
        "F": (1, 1),
        "R": (2, 1),
        "B": (3, 1),
        "D": (1, 2),
    }
    for f_idx, face in enumerate(FACES):
        gx, gy = net_positions[face]
        fx0 = net_x0 + gx * 3 * net_cell
        fy0 = net_y0 + gy * 3 * net_cell
        for idx in range(9):
            r, c = divmod(idx, 3)
            sx0 = fx0 + c * net_cell
            sy0 = fy0 + r * net_cell
            resolved_face = scan.resolution.facelets[f_idx * 9 + idx]
            rgb = scan.resolution.center_rgb[resolved_face]
            cv2.rectangle(
                canvas,
                (sx0 + 1, sy0 + 1),
                (sx0 + net_cell - 2, sy0 + net_cell - 2),
                _rgb_to_bgr_tuple(rgb),
                -1,
            )
            cv2.rectangle(
                canvas,
                (sx0 + 1, sy0 + 1),
                (sx0 + net_cell - 2, sy0 + net_cell - 2),
                (18, 18, 18),
                1,
            )
            cv2.putText(
                canvas,
                resolved_face,
                (sx0 + 10, sy0 + 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                _text_color_for_bg(rgb),
                1,
                cv2.LINE_AA,
            )

    # Bottom-right: summary panel
    info_x = net_x0 + net_w + 36
    info_y = net_y0 + 18
    status_color = (90, 220, 120) if scan.resolution.valid else (80, 90, 240)
    summary_lines: list[tuple[str, tuple[int, int, int]]] = [
        (
            (f"State valid: {'YES' if scan.resolution.valid else 'NO'} "
            f"({scan.resolution.validation_message})"),
            status_color,
        ),
        (
            (f"Color fit: mean dE00={scan.resolution.mean_delta_e:.2f}, "
            f"max dE00={scan.resolution.max_delta_e:.2f}"),
            (225, 225, 225),
        ),
        (
            f"Parity repair used: {'yes' if scan.resolution.repaired else 'no'}",
            (240, 200, 90) if scan.resolution.repaired else (190, 190, 190),
        ),
        (f"Facelets: {scan.resolution.facelets[:27]}", (195, 215, 240)),
        (f"          {scan.resolution.facelets[27:]}", (195, 215, 240)),
    ]
    if solution_moves is not None:
        sol_text = " ".join(solution_moves) if solution_moves else "(already solved)"
        summary_lines.append(
            (f"Kociemba ({len(solution_moves)} moves): {sol_text}", (130, 235, 195))
        )
    for w_msg in scan.warnings[:4]:
        summary_lines.append((f"Warn: {w_msg[:74]}", (90, 190, 245)))

    for idx, (text, color) in enumerate(summary_lines):
        cv2.putText(
            canvas,
            text,
            (info_x, info_y + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), canvas)

    return canvas


def render_synthetic_face_photo(
    face_stickers: str,
    *,
    realistic: bool = True,
    rng: np.random.Generator | None = None,
    face_size: int = 360,
    canvas_size: int = 560,
    palette_rgb: dict[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Render a synthetic photo of a single 3x3 cube face (for testing without hardware).

    When `realistic=True`, adds perspective tilt, a desk background, directional
    lighting gradient, slight per-photo white-balance shift, subtle glare, and noise.
    """
    if len(face_stickers) != 9:
        raise ValueError("face_stickers must have length 9")
    rng = rng if rng is not None else np.random.default_rng(0)
    palette = palette_rgb if palette_rgb is not None else STANDARD_FACE_RGB

    # Draw clean face on black cube plastic
    face_img = np.full((face_size, face_size, 3), 24, dtype=np.uint8)
    cell = face_size // 3
    gap = max(6, face_size // 40)

    for idx, ch in enumerate(face_stickers):
        r, c = divmod(idx, 3)
        rgb = np.array(palette[ch], dtype=np.float64)
        if realistic:
            # Tiny per-sticker pigment variance
            rgb = np.clip(rgb + rng.normal(0.0, 4.0, size=3), 0, 255)
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        x0 = c * cell + gap
        y0 = r * cell + gap
        x1 = (c + 1) * cell - gap
        y1 = (r + 1) * cell - gap
        cv2.rectangle(face_img, (x0, y0), (x1, y1), bgr, -1)

    if not realistic:
        return face_img

    # Create warm wooden workbench-style background
    bg = np.full((canvas_size, canvas_size, 3), (118, 158, 195), dtype=np.float32)
    noise_bg = rng.normal(0.0, 4.0, size=bg.shape).astype(np.float32)
    bg = np.clip(bg + noise_bg, 0, 255).astype(np.uint8)

    # Apply mild perspective warp onto the center of the canvas
    margin = (canvas_size - face_size) * 0.5
    base_dst = np.array(
        [
            [margin, margin],
            [canvas_size - margin, margin],
            [canvas_size - margin, canvas_size - margin],
            [margin, canvas_size - margin],
        ],
        dtype=np.float32,
    )
    jitter = rng.uniform(-18.0, 18.0, size=(4, 2)).astype(np.float32)
    dst_quad = base_dst + jitter
    src_quad = np.array(
        [[0, 0], [face_size - 1, 0], [face_size - 1, face_size - 1], [0, face_size - 1]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped_face = cv2.warpPerspective(face_img, mat, (canvas_size, canvas_size))
    mask = cv2.warpPerspective(
        np.full((face_size, face_size), 255, dtype=np.uint8),
        mat,
        (canvas_size, canvas_size),
    )

    composite = np.where(mask[:, :, None] > 127, warped_face, bg).astype(np.float32)

    # Directional lighting gradient + slight per-shot white-balance shift
    yy, xx = np.mgrid[0:canvas_size, 0:canvas_size].astype(np.float32) / canvas_size
    gx = float(rng.uniform(-0.14, 0.14))
    gy = float(rng.uniform(-0.14, 0.14))
    grad = 1.0 + gx * (xx - 0.5) + gy * (yy - 0.5)
    wb_shift = rng.uniform(0.93, 1.07, size=(1, 1, 3)).astype(np.float32)
    composite = composite * grad[:, :, None] * wb_shift

    # Small off-center specular highlight spot + sensor noise
    spot_x = float(rng.uniform(0.28, 0.72)) * canvas_size
    spot_y = float(rng.uniform(0.28, 0.72)) * canvas_size
    dist2 = (xx * canvas_size - spot_x) ** 2 + (yy * canvas_size - spot_y) ** 2
    glare = 32.0 * np.exp(-dist2 / (2.0 * 32.0**2))
    composite = composite + glare[:, :, None]
    composite += rng.normal(0.0, 3.0, size=composite.shape).astype(np.float32)
    return np.clip(composite, 0, 255).astype(np.uint8)


def generate_sample_photo_set(
    facelets: str,
    output_dir: Path | str,
    *,
    realistic: bool = True,
    seed: int = 42,
    scramble: str | None = None,
) -> Path:
    """Generate 6 synthetic face photos (U.png .. B.png) plus ground_truth.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    for f_idx, face in enumerate(FACES):
        face_slice = facelets[f_idx * 9 : (f_idx + 1) * 9]
        img = render_synthetic_face_photo(face_slice, realistic=realistic, rng=rng)
        cv2.imwrite(str(out / f"{face}.png"), img)

    meta = {
        "facelets": facelets,
        "scramble": scramble,
        "realistic": realistic,
        "seed": seed,
        "color_names": list(NAMED_REFERENCE_RGBS.keys()),
    }
    (out / "ground_truth.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
