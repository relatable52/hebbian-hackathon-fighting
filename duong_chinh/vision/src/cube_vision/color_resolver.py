"""CIEDE2000 + combinatorial Rubik's cube color resolver.

Maps 54 raw sampled RGB values (in Kociemba facelet order U, R, F, D, L, B)
to a combinatorially valid, solvable 54-character facelet string using:
  1. The 6 measured center stickers as lighting-calibrated CIE Lab references.
  2. Exact CIEDE2000 perceptual color distance (with configurable lightness tolerance).
  3. Global optimal matching (Hungarian algorithm) for the 12 edges and 8 corners.
  4. Parity verification and minimum-cost auto-repair for borderline lighting ambiguities.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment

from cube_vision.cube_model import (
    CENTER_INDICES,
    CORNER_SLOTS,
    EDGE_SLOTS,
    FACES,
    check_cubie_invariants,
    permutation_parity,
)

# Approximate reference RGBs only used to give human-readable color names in logs/debug UI.
NAMED_REFERENCE_RGBS: dict[str, tuple[float, float, float]] = {
    "white": (240.0, 240.0, 240.0),
    "yellow": (245.0, 220.0, 40.0),
    "red": (195.0, 30.0, 30.0),
    "orange": (245.0, 120.0, 20.0),
    "blue": (25.0, 75.0, 195.0),
    "green": (25.0, 160.0, 65.0),
}


@dataclass(frozen=True)
class ColorResolutionResult:
    """Output of resolving 54 raw sticker RGBs into a 3x3x3 facelet state."""

    facelets: str
    valid: bool
    validation_message: str
    repaired: bool
    repair_notes: tuple[str, ...]
    mean_delta_e: float
    max_delta_e: float
    sticker_delta_e: tuple[float, ...]
    center_rgb: dict[str, tuple[float, float, float]]
    center_color_names: dict[str, str]


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB array of shape (..., 3) in [0, 255] to CIE Lab (D65)."""
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    # Inverse sRGB companding
    linear = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)

    # Linear sRGB -> XYZ (D65)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = linear @ m.T

    # Normalize by D65 reference white
    ref_white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    xyz_n = xyz / ref_white

    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_n > epsilon, np.cbrt(xyz_n), (kappa * xyz_n + 16.0) / 116.0)

    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def ciede2000(
    lab1: np.ndarray,
    lab2: np.ndarray,
    *,
    k_l: float = 1.5,
    k_c: float = 1.0,
    k_h: float = 1.0,
) -> np.ndarray:
    """Compute exact CIEDE2000 color difference between broadcastable Lab arrays.

    Default k_l=1.5 slightly relaxes lightness sensitivity relative to hue/chroma,
    improving robustness to shadows and slight exposure shifts across photos.
    """
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    C_bar = 0.5 * (C1 + C2)

    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0**7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = np.sqrt(a1_p * a1_p + b1 * b1)
    C2_p = np.sqrt(a2_p * a2_p + b2 * b2)

    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    C_prod = C1_p * C2_p
    dh_raw = h2_p - h1_p
    dh_p = np.where(
        C_prod == 0.0,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )
    dH_p = 2.0 * np.sqrt(C_prod) * np.sin(np.radians(0.5 * dh_p))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    h_sum = h1_p + h2_p
    H_bar_p = np.where(
        C_prod == 0.0,
        h_sum,
        np.where(
            np.abs(h1_p - h2_p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(H_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * H_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * H_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * H_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((H_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p**7
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0**7))

    L_term = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    term_L = dL_p / (k_l * S_L)
    term_C = dC_p / (k_c * S_C)
    term_H = dH_p / (k_h * S_H)
    return np.sqrt(
        np.maximum(0.0, term_L**2 + term_C**2 + term_H**2 + R_T * term_C * term_H)
    )


def _name_center_colors(
    center_rgb: dict[str, tuple[float, float, float]],
) -> dict[str, str]:
    """Assign each of the 6 center RGBs to a unique human-readable color name."""
    names = list(NAMED_REFERENCE_RGBS.keys())
    ref_lab = rgb_to_lab(np.array([NAMED_REFERENCE_RGBS[n] for n in names]))
    obs_lab = rgb_to_lab(np.array([center_rgb[f] for f in FACES]))
    cost = ciede2000(obs_lab[:, None, :], ref_lab[None, :, :], k_l=1.2)
    row_ind, col_ind = linear_sum_assignment(cost)
    return {FACES[r]: names[c] for r, c in zip(row_ind, col_ind, strict=True)}


def _best_edge_orientations(
    edge_perm: list[int],
    edge_ori_costs: np.ndarray,
) -> tuple[list[int], float, bool]:
    """Choose globally optimal even-parity edge orientations for a fixed edge assignment."""
    flips = [int(np.argmin(edge_ori_costs[s, edge_perm[s]])) for s in range(12)]
    base_cost = sum(float(edge_ori_costs[s, edge_perm[s], flips[s]]) for s in range(12))
    if sum(flips) % 2 == 0:
        return flips, base_cost, False

    # Flip the single edge with the smallest cost penalty
    best_slot = min(
        range(12),
        key=lambda s: float(
            edge_ori_costs[s, edge_perm[s], 1 - flips[s]]
            - edge_ori_costs[s, edge_perm[s], flips[s]]
        ),
    )
    penalty = float(
        edge_ori_costs[best_slot, edge_perm[best_slot], 1 - flips[best_slot]]
        - edge_ori_costs[best_slot, edge_perm[best_slot], flips[best_slot]]
    )
    flips[best_slot] = 1 - flips[best_slot]
    return flips, base_cost + penalty, True


def _best_corner_orientations(
    corner_perm: list[int],
    corner_ori_costs: np.ndarray,
) -> tuple[list[int], float, bool]:
    """Choose globally optimal mod-3-valid corner twists for a fixed corner assignment."""
    twists = [int(np.argmin(corner_ori_costs[s, corner_perm[s]])) for s in range(8)]
    base_cost = sum(
        float(corner_ori_costs[s, corner_perm[s], twists[s]]) for s in range(8)
    )
    rem = sum(twists) % 3
    if rem == 0:
        return twists, base_cost, False

    delta_single = (3 - rem) % 3  # twisting 1 corner by delta_single fixes sum % 3
    delta_pair = rem  # twisting 2 corners each by delta_pair also fixes sum % 3

    best_penalty = float("inf")
    best_twists = list(twists)

    # Try all 8 single-corner adjustments
    for s in range(8):
        new_t = (twists[s] + delta_single) % 3
        pen = float(
            corner_ori_costs[s, corner_perm[s], new_t]
            - corner_ori_costs[s, corner_perm[s], twists[s]]
        )
        if pen < best_penalty:
            best_penalty = pen
            cand = list(twists)
            cand[s] = new_t
            best_twists = cand

    # Try all 28 two-corner adjustments
    for i in range(8):
        ti = (twists[i] + delta_pair) % 3
        pi = float(
            corner_ori_costs[i, corner_perm[i], ti]
            - corner_ori_costs[i, corner_perm[i], twists[i]]
        )
        for j in range(i + 1, 8):
            tj = (twists[j] + delta_pair) % 3
            pj = float(
                corner_ori_costs[j, corner_perm[j], tj]
                - corner_ori_costs[j, corner_perm[j], twists[j]]
            )
            if pi + pj < best_penalty:
                best_penalty = pi + pj
                cand = list(twists)
                cand[i] = ti
                cand[j] = tj
                best_twists = cand

    return best_twists, base_cost + best_penalty, True


def resolve_colors(
    sticker_rgbs: np.ndarray | list[tuple[float, float, float]] | list[list[float]],
    *,
    k_l: float = 1.5,
    auto_repair_parity: bool = True,
) -> ColorResolutionResult:
    """Resolve 54 sampled RGB values into a validated 54-char Kociemba facelet string.

    Args:
        sticker_rgbs: Array-like of shape (54, 3) with RGB values in [0, 255],
            ordered by faces U (0..8), R (9..17), F (18..26), D (27..35), L (36..44), B (45..53).
        k_l: CIEDE2000 lightness weighting factor (higher = more shadow/exposure tolerance).
        auto_repair_parity: If True, enforce Rubik's cube edge/corner/permutation parity
            by selecting the minimum-cost valid repair when a borderline sticker flips parity.
    """
    rgbs = np.asarray(sticker_rgbs, dtype=np.float64)
    if rgbs.shape != (54, 3):
        raise ValueError(f"Expected sticker_rgbs of shape (54, 3), got {rgbs.shape}")

    face_to_id = {f: idx for idx, f in enumerate(FACES)}
    center_rgb = {
        f: tuple(float(v) for v in rgbs[CENTER_INDICES[f]]) for f in FACES
    }
    center_color_names = _name_center_colors(center_rgb)

    obs_lab = rgb_to_lab(rgbs)  # (54, 3)
    ref_lab = np.array([obs_lab[CENTER_INDICES[f]] for f in FACES])  # (6, 3)

    # Full 54 x 6 CIEDE2000 distance matrix: dist[sticker_idx, face_id]
    dist = ciede2000(obs_lab[:, None, :], ref_lab[None, :, :], k_l=k_l)

    # 1. Build 12 x 12 x 2 edge orientation cost tensor
    edge_ori_costs = np.zeros((12, 12, 2), dtype=np.float64)
    for s_idx, (_, (ia, ib), _) in enumerate(EDGE_SLOTS):
        for c_idx, (_, _, (ca, cb)) in enumerate(EDGE_SLOTS):
            fa, fb = face_to_id[ca], face_to_id[cb]
            edge_ori_costs[s_idx, c_idx, 0] = dist[ia, fa] + dist[ib, fb]
            edge_ori_costs[s_idx, c_idx, 1] = dist[ia, fb] + dist[ib, fa]

    edge_min_cost = edge_ori_costs.min(axis=2)
    _, edge_col = linear_sum_assignment(edge_min_cost)
    edge_perm = [int(c) for c in edge_col]

    # 2. Build 8 x 8 x 3 corner twist cost tensor
    corner_ori_costs = np.zeros((8, 8, 3), dtype=np.float64)
    for s_idx, (_, (i0, i1, i2), _) in enumerate(CORNER_SLOTS):
        for c_idx, (_, _, (c0, c1, c2)) in enumerate(CORNER_SLOTS):
            f0, f1, f2 = face_to_id[c0], face_to_id[c1], face_to_id[c2]
            corner_ori_costs[s_idx, c_idx, 0] = (
                dist[i0, f0] + dist[i1, f1] + dist[i2, f2]
            )
            corner_ori_costs[s_idx, c_idx, 1] = (
                dist[i0, f2] + dist[i1, f0] + dist[i2, f1]
            )
            corner_ori_costs[s_idx, c_idx, 2] = (
                dist[i0, f1] + dist[i1, f2] + dist[i2, f0]
            )

    corner_min_cost = corner_ori_costs.min(axis=2)
    _, corner_col = linear_sum_assignment(corner_min_cost)
    corner_perm = [int(c) for c in corner_col]

    repair_notes: list[str] = []
    repaired = False

    if auto_repair_parity:
        edge_flips, edge_cost, edge_repaired = _best_edge_orientations(
            edge_perm, edge_ori_costs
        )
        corner_twists, corner_cost, corner_repaired = _best_corner_orientations(
            corner_perm, corner_ori_costs
        )
        if edge_repaired:
            repaired = True
            repair_notes.append("Adjusted lowest-margin edge flip to satisfy parity")
        if corner_repaired:
            repaired = True
            repair_notes.append("Adjusted lowest-margin corner twist to satisfy parity")

        # Check permutation parity; if mismatched, pick lowest-cost single edge or corner swap
        if permutation_parity(edge_perm) != permutation_parity(corner_perm):
            repaired = True
            best_total = float("inf")
            best_solution: tuple[list[int], list[int], list[int], list[int], str] | None = None

            # Candidate edge swaps (66 pairs)
            for i in range(12):
                for j in range(i + 1, 12):
                    cand_ep = list(edge_perm)
                    cand_ep[i], cand_ep[j] = cand_ep[j], cand_ep[i]
                    cand_flips, cand_ecost, _ = _best_edge_orientations(
                        cand_ep, edge_ori_costs
                    )
                    total = cand_ecost + corner_cost
                    if total < best_total:
                        best_total = total
                        best_solution = (
                            cand_ep,
                            cand_flips,
                            corner_perm,
                            corner_twists,
                            (f"Swapped edge slots {EDGE_SLOTS[i][0]} and {EDGE_SLOTS[j][0]} "
                            f"to satisfy permutation parity"),
                        )

            # Candidate corner swaps (28 pairs)
            for i in range(8):
                for j in range(i + 1, 8):
                    cand_cp = list(corner_perm)
                    cand_cp[i], cand_cp[j] = cand_cp[j], cand_cp[i]
                    cand_twists, cand_ccost, _ = _best_corner_orientations(
                        cand_cp, corner_ori_costs
                    )
                    total = edge_cost + cand_ccost
                    if total < best_total:
                        best_total = total
                        best_solution = (
                            edge_perm,
                            edge_flips,
                            cand_cp,
                            cand_twists,
                            (f"Swapped corner slots {CORNER_SLOTS[i][0]} and "
                            f"{CORNER_SLOTS[j][0]} to satisfy permutation parity"),
                        )

            if best_solution is not None:
                edge_perm, edge_flips, corner_perm, corner_twists, note = best_solution
                repair_notes.append(note)
    else:
        edge_flips = [
            int(np.argmin(edge_ori_costs[s, edge_perm[s]])) for s in range(12)
        ]
        corner_twists = [
            int(np.argmin(corner_ori_costs[s, corner_perm[s]])) for s in range(8)
        ]

    # Reconstruct 54-char facelet string
    facelets = [""] * 54
    for f in FACES:
        facelets[CENTER_INDICES[f]] = f

    for s_idx, (_, (ia, ib), _) in enumerate(EDGE_SLOTS):
        ca, cb = EDGE_SLOTS[edge_perm[s_idx]][2]
        if edge_flips[s_idx] == 0:
            facelets[ia], facelets[ib] = ca, cb
        else:
            facelets[ia], facelets[ib] = cb, ca

    for s_idx, (_, (i0, i1, i2), _) in enumerate(CORNER_SLOTS):
        c0, c1, c2 = CORNER_SLOTS[corner_perm[s_idx]][2]
        twist = corner_twists[s_idx]
        if twist == 0:
            facelets[i0], facelets[i1], facelets[i2] = c0, c1, c2
        elif twist == 1:
            facelets[i0], facelets[i1], facelets[i2] = c2, c0, c1
        else:
            facelets[i0], facelets[i1], facelets[i2] = c1, c2, c0

    facelet_str = "".join(facelets)
    valid, validation_msg = check_cubie_invariants(facelet_str)

    sticker_de = tuple(
        float(dist[idx, face_to_id[ch]]) for idx, ch in enumerate(facelet_str)
    )
    non_center_de = [
        de for idx, de in enumerate(sticker_de) if idx not in CENTER_INDICES.values()
    ]
    return ColorResolutionResult(
        facelets=facelet_str,
        valid=valid,
        validation_message=validation_msg,
        repaired=repaired,
        repair_notes=tuple(repair_notes),
        mean_delta_e=float(np.mean(non_center_de)),
        max_delta_e=float(np.max(non_center_de)),
        sticker_delta_e=sticker_de,
        center_rgb=center_rgb,
        center_color_names=center_color_names,
    )


# Row-major index permutations for rotating a 3x3 face by k*90 degrees clockwise
FACE_ROT_CW_PERMS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8),  # 0 deg
    (6, 3, 0, 7, 4, 1, 8, 5, 2),  # 90 deg CW
    (8, 7, 6, 5, 4, 3, 2, 1, 0),  # 180 deg
    (2, 5, 8, 1, 4, 7, 0, 3, 6),  # 270 deg CW (90 deg CCW)
)

_EDGE_LOOKUP: dict[tuple[str, str], tuple[int, int]] = {}
for _e_idx, (_e_name, _e_slots, (_ea, _eb)) in enumerate(EDGE_SLOTS):
    _EDGE_LOOKUP[(_ea, _eb)] = (_e_idx, 0)
    _EDGE_LOOKUP[(_eb, _ea)] = (_e_idx, 1)

_CORNER_LOOKUP: dict[tuple[str, str, str], tuple[int, int]] = {}
for _c_idx, (_c_name, _c_slots, (_c0, _c1, _c2)) in enumerate(CORNER_SLOTS):
    _CORNER_LOOKUP[(_c0, _c1, _c2)] = (_c_idx, 0)
    _CORNER_LOOKUP[(_c2, _c0, _c1)] = (_c_idx, 1)
    _CORNER_LOOKUP[(_c1, _c2, _c0)] = (_c_idx, 2)


@dataclass(frozen=True)
class AutoOrientResult:
    """Result of searching all 4^6 = 4,096 face rotations to auto-orient photos."""

    resolution: ColorResolutionResult
    rotations_cw: dict[str, int]  # face -> 0, 1, 2, or 3 quarter-turns CW applied
    ambiguous: bool
    num_valid_unrepaired: int


def rotate_face_rgbs(
    sticker_rgbs: np.ndarray,
    rotations_cw: tuple[int, int, int, int, int, int],
) -> np.ndarray:
    """Return a copy of (54, 3) sticker RGBs with each face rotated k*90 deg CW."""
    out = np.empty_like(sticker_rgbs)
    for f_idx, k in enumerate(rotations_cw):
        base = f_idx * 9
        perm = FACE_ROT_CW_PERMS[k % 4]
        for dst, src in enumerate(perm):
            out[base + dst] = sticker_rgbs[base + src]
    return out


def _fast_cubie_defect_score(labels: list[str]) -> int:
    """Fast heuristic defect score (0 = exact valid solvable 3x3x3 state)."""
    defects = 0
    seen_edges = 0
    edge_flip = 0
    edge_perm: list[int] = []

    for _, (ia, ib), _ in EDGE_SLOTS:
        hit = _EDGE_LOOKUP.get((labels[ia], labels[ib]))
        if hit is None:
            defects += 3
        else:
            cid, flip = hit
            bit = 1 << cid
            if seen_edges & bit:
                defects += 2
            else:
                seen_edges |= bit
                edge_flip ^= flip
                edge_perm.append(cid)

    seen_corners = 0
    corner_twist = 0
    corner_perm: list[int] = []
    for _, (i0, i1, i2), _ in CORNER_SLOTS:
        hit = _CORNER_LOOKUP.get((labels[i0], labels[i1], labels[i2]))
        if hit is None:
            defects += 3
        else:
            cid, twist = hit
            bit = 1 << cid
            if seen_corners & bit:
                defects += 2
            else:
                seen_corners |= bit
                corner_twist += twist
                corner_perm.append(cid)

    if defects == 0:
        if edge_flip != 0:
            defects += 1
        if corner_twist % 3 != 0:
            defects += 1
        if permutation_parity(edge_perm) != permutation_parity(corner_perm):
            defects += 1
    return defects


def resolve_colors_auto_orient(
    sticker_rgbs: np.ndarray | list[tuple[float, float, float]] | list[list[float]],
    *,
    k_l: float = 1.5,
    auto_repair_parity: bool = True,
    max_candidates: int = 32,
) -> AutoOrientResult:
    """Search all 4^6 = 4,096 face rotations and return the best valid cube state.

    Uses a fast cubie-consistency pre-filter across all 4,096 rotations (~15 ms),
    then runs exact CIEDE2000 + Hungarian resolution on the top candidates.
    """
    rgbs = np.asarray(sticker_rgbs, dtype=np.float64)
    if rgbs.shape != (54, 3):
        raise ValueError(f"Expected sticker_rgbs of shape (54, 3), got {rgbs.shape}")

    obs_lab = rgb_to_lab(rgbs)
    ref_lab = np.array([obs_lab[CENTER_INDICES[f]] for f in FACES])
    dist = ciede2000(obs_lab[:, None, :], ref_lab[None, :, :], k_l=k_l)

    # Precompute the 4 rotated 9-element nearest-label slices for each face
    nearest = [FACES[int(np.argmin(dist[i]))] for i in range(54)]
    for f in FACES:
        nearest[CENTER_INDICES[f]] = f

    face_rot_labels: list[list[list[str]]] = []
    for f_idx in range(6):
        base = f_idx * 9
        raw_face = nearest[base : base + 9]
        face_rot_labels.append(
            [[raw_face[src] for src in FACE_ROT_CW_PERMS[k]] for k in range(4)]
        )

    scored: list[tuple[int, int, tuple[int, int, int, int, int, int]]] = []
    for r0, r1, r2, r3, r4, r5 in product(range(4), repeat=6):
        labels = (
            face_rot_labels[0][r0]
            + face_rot_labels[1][r1]
            + face_rot_labels[2][r2]
            + face_rot_labels[3][r3]
            + face_rot_labels[4][r4]
            + face_rot_labels[5][r5]
        )
        defect = _fast_cubie_defect_score(labels)
        num_rot = (r0 != 0) + (r1 != 0) + (r2 != 0) + (r3 != 0) + (r4 != 0) + (r5 != 0)
        scored.append((defect, num_rot, (r0, r1, r2, r3, r4, r5)))

    scored.sort(key=lambda item: (item[0], item[1]))

    # Keep all zero-defect rotations plus top candidates up to max_candidates, plus identity
    zero_defect = [item[2] for item in scored if item[0] == 0]
    candidate_rots: list[tuple[int, int, int, int, int, int]] = list(zero_defect)
    seen_rots = set(candidate_rots)
    for _, _, rots in scored:
        if len(candidate_rots) >= max(max_candidates, len(zero_defect) + 8):
            break
        if rots not in seen_rots:
            seen_rots.add(rots)
            candidate_rots.append(rots)
    identity = (0, 0, 0, 0, 0, 0)
    if identity not in seen_rots:
        candidate_rots.append(identity)

    evaluated: list[tuple[tuple[int, int, float, int], tuple[int, int, int, int, int, int], ColorResolutionResult]] = []
    for rots in candidate_rots:
        rot_rgbs = rotate_face_rgbs(rgbs, rots)
        res = resolve_colors(rot_rgbs, k_l=k_l, auto_repair_parity=auto_repair_parity)
        num_rot = sum(k != 0 for k in rots)
        rank = (
            0 if res.valid else 1,
            0 if not res.repaired else 1,
            round(res.mean_delta_e, 4),
            num_rot,
        )
        evaluated.append((rank, rots, res))

    evaluated.sort(key=lambda item: item[0])
    _, best_rots, best_res = evaluated[0]

    # Count distinct valid unrepaired cube states near the best CIEDE2000 fit
    distinct_good_states: set[str] = set()
    for _, _, res in evaluated:
        if (
            res.valid
            and not res.repaired
            and res.mean_delta_e <= best_res.mean_delta_e + 0.5
        ):
            distinct_good_states.add(res.facelets)

    return AutoOrientResult(
        resolution=best_res,
        rotations_cw={f: k for f, k in zip(FACES, best_rots, strict=True)},
        ambiguous=len(distinct_good_states) > 1,
        num_valid_unrepaired=len(distinct_good_states),
    )
