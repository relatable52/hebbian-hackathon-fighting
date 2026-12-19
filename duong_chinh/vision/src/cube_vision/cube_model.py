"""3x3x3 Rubik's cube geometry, orientation tracking, and symbolic state simulation.

Uses the standard Kociemba facelet order:
    U (0..8), R (9..17), F (18..26), D (27..35), L (36..44), B (45..53)

Face orientation convention (standard unfolded cube net):
    - U: F at bottom, R at right
    - R: U at top, F at left, B at right
    - F: U at top, R at right
    - D: F at top, R at right
    - L: U at top, F at right, B at left
    - B: U at top, R at left, L at right
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

FACES: tuple[str, ...] = ("U", "R", "F", "D", "L", "B")
SOLVED_FACELETS: str = "".join(face * 9 for face in FACES)

# 0-based indices of the 6 center stickers
CENTER_INDICES: dict[str, int] = {face: idx * 9 + 4 for idx, face in enumerate(FACES)}

# Canonical 12 edges: (name, (idx_a, idx_b), (color_a, color_b))
# Orientation matches Kociemba's convention (U/D first for U/D edges, F/B first for middle slice).
EDGE_SLOTS: tuple[tuple[str, tuple[int, int], tuple[str, str]], ...] = (
    ("UR", (5, 10), ("U", "R")),
    ("UF", (7, 19), ("U", "F")),
    ("UL", (3, 37), ("U", "L")),
    ("UB", (1, 46), ("U", "B")),
    ("DR", (32, 16), ("D", "R")),
    ("DF", (28, 25), ("D", "F")),
    ("DL", (30, 43), ("D", "L")),
    ("DB", (34, 52), ("D", "B")),
    ("FR", (23, 12), ("F", "R")),
    ("FL", (21, 41), ("F", "L")),
    ("BL", (50, 39), ("B", "L")),
    ("BR", (48, 14), ("B", "R")),
)

# Canonical 8 corners in clockwise order viewed from outside, starting with U/D facelet.
CORNER_SLOTS: tuple[tuple[str, tuple[int, int, int], tuple[str, str, str]], ...] = (
    ("URF", (8, 9, 20), ("U", "R", "F")),
    ("UFL", (6, 18, 38), ("U", "F", "L")),
    ("ULB", (0, 36, 47), ("U", "L", "B")),
    ("UBR", (2, 45, 11), ("U", "B", "R")),
    ("DFR", (29, 26, 15), ("D", "F", "R")),
    ("DLF", (27, 44, 24), ("D", "L", "F")),
    ("DBL", (33, 53, 42), ("D", "B", "L")),
    ("DRB", (35, 17, 51), ("D", "R", "B")),
)

Vec3 = tuple[int, int, int]
FaceletKey = tuple[Vec3, Vec3]  # (cubie_pos, face_normal)

FACE_NORMALS: dict[str, Vec3] = {
    "U": (0, 1, 0),
    "R": (1, 0, 0),
    "F": (0, 0, 1),
    "D": (0, -1, 0),
    "L": (-1, 0, 0),
    "B": (0, 0, -1),
}
NORMAL_TO_FACE: dict[Vec3, str] = {v: k for k, v in FACE_NORMALS.items()}


def _facelet_key(face: str, row: int, col: int) -> FaceletKey:
    """Return 3D (cubie_pos, normal) for sticker (row, col) on a given face."""
    if face == "U":
        return ((col - 1, 1, row - 1), (0, 1, 0))
    if face == "R":
        return ((1, 1 - row, 1 - col), (1, 0, 0))
    if face == "F":
        return ((col - 1, 1 - row, 1), (0, 0, 1))
    if face == "D":
        return ((col - 1, -1, 1 - row), (0, -1, 0))
    if face == "L":
        return ((-1, 1 - row, col - 1), (-1, 0, 0))
    if face == "B":
        return ((1 - col, 1 - row, -1), (0, 0, -1))
    raise ValueError(f"Unknown face: {face}")


_INDEX_TO_KEY: tuple[FaceletKey, ...] = tuple(
    _facelet_key(face, idx // 3, idx % 3)
    for face in FACES
    for idx in range(9)
)
_KEY_TO_INDEX: dict[FaceletKey, int] = {
    key: idx for idx, key in enumerate(_INDEX_TO_KEY)
}


def _rot_x_cw(v: Vec3) -> Vec3:
    return (v[0], v[2], -v[1])


def _rot_x_ccw(v: Vec3) -> Vec3:
    return (v[0], -v[2], v[1])


def _rot_y_cw(v: Vec3) -> Vec3:
    return (-v[2], v[1], v[0])


def _rot_y_ccw(v: Vec3) -> Vec3:
    return (v[2], v[1], -v[0])


def _rot_z_cw(v: Vec3) -> Vec3:
    return (v[1], -v[0], v[2])


def _rot_z_ccw(v: Vec3) -> Vec3:
    return (-v[1], v[0], v[2])


def _build_permutation(
    rot_fn: Callable[[Vec3], Vec3],
    predicate: Callable[[Vec3], bool],
) -> tuple[int, ...]:
    """Build destination-indexed permutation: new_state[dst] = old_state[perm[dst]]."""
    perm = list(range(54))
    for src_idx, (pos, normal) in enumerate(_INDEX_TO_KEY):
        if predicate(pos):
            dst_key = (rot_fn(pos), rot_fn(normal))
            dst_idx = _KEY_TO_INDEX[dst_key]
            perm[dst_idx] = src_idx
    return tuple(perm)


def _compose_perm(p1: tuple[int, ...], p2: tuple[int, ...]) -> tuple[int, ...]:
    """Compose two destination-indexed permutations: apply p1 then p2."""
    return tuple(p1[p2[i]] for i in range(54))


def _build_all_move_perms() -> dict[str, tuple[int, ...]]:
    base: dict[str, tuple[int, ...]] = {
        "U": _build_permutation(_rot_y_cw, lambda p: p[1] == 1),
        "D": _build_permutation(_rot_y_ccw, lambda p: p[1] == -1),
        "R": _build_permutation(_rot_x_cw, lambda p: p[0] == 1),
        "L": _build_permutation(_rot_x_ccw, lambda p: p[0] == -1),
        "F": _build_permutation(_rot_z_cw, lambda p: p[2] == 1),
        "B": _build_permutation(_rot_z_ccw, lambda p: p[2] == -1),
        # Whole-cube rotations (WCA standard: x follows R, y follows U, z follows F)
        "x": _build_permutation(_rot_x_cw, lambda _p: True),
        "y": _build_permutation(_rot_y_cw, lambda _p: True),
        "z": _build_permutation(_rot_z_cw, lambda _p: True),
    }
    perms: dict[str, tuple[int, ...]] = {}
    for name, cw in base.items():
        half = _compose_perm(cw, cw)
        ccw = _compose_perm(half, cw)
        perms[name] = cw
        perms[f"{name}2"] = half
        perms[f"{name}'"] = ccw
    return perms


MOVE_PERMS: dict[str, tuple[int, ...]] = _build_all_move_perms()

WHOLE_CUBE_ROTATIONS: tuple[str, ...] = (
    "x",
    "x'",
    "x2",
    "y",
    "y'",
    "y2",
    "z",
    "z'",
    "z2",
)


def parse_moves(moves: str | list[str] | tuple[str, ...]) -> list[str]:
    """Parse a space-separated move string or sequence into validated move tokens."""
    tokens = moves.split() if isinstance(moves, str) else list(moves)
    cleaned: list[str] = []
    for tok in tokens:
        t = tok.strip()
        if not t:
            continue
        if t not in MOVE_PERMS:
            raise ValueError(f"Unsupported move token: {t!r}")
        cleaned.append(t)
    return cleaned


def apply_move(facelets: str, move: str) -> str:
    """Apply a single Singmaster face move or whole-cube rotation (x, y, z)."""
    if len(facelets) != 54:
        raise ValueError(f"Expected 54 facelets, got {len(facelets)}")
    perm = MOVE_PERMS[move]
    return "".join(facelets[src] for src in perm)


def apply_moves(facelets: str, moves: str | list[str] | tuple[str, ...]) -> str:
    """Apply a sequence of moves to a 54-char facelet string."""
    state = facelets
    for move in parse_moves(moves):
        state = apply_move(state, move)
    return state


def normalize_to_centers(facelets: str) -> str:
    """Relabel facelets so that the 6 current centers are named U, R, F, D, L, B.

    Useful after whole-cube rotations so Kociemba (which expects U, R, F, D, L, B
    at the 6 center slots) can solve or verify the cube in its current physical frame.
    """
    if len(facelets) != 54:
        raise ValueError(f"Expected 54 facelets, got {len(facelets)}")
    center_to_slot = {facelets[CENTER_INDICES[slot]]: slot for slot in FACES}
    if len(center_to_slot) != 6:
        raise ValueError("Centers must be 6 distinct colors")
    return "".join(center_to_slot[ch] for ch in facelets)


def is_solved_any_orientation(facelets: str) -> bool:
    """Return True if every face is monochromatic (solved in any 3D orientation)."""
    if len(facelets) != 54:
        return False
    return all(len(set(facelets[i : i + 9])) == 1 for i in range(0, 54, 9))


@dataclass(frozen=True)
class CubeOrientation:
    """Tracks which logical face sits on each physical slot of the fixture.

    Slot tuple order matches FACES = (U, R, F, D, L, B), meaning:
        slots[0] = logical face currently on physical TOP (U)
        slots[1] = logical face currently on physical RIGHT (R)
        slots[2] = logical face currently on physical FRONT (F)
        slots[3] = logical face currently on physical BOTTOM (D)
        slots[4] = logical face currently on physical LEFT (L)
        slots[5] = logical face currently on physical BACK (B)
    """

    slots: tuple[str, str, str, str, str, str] = ("U", "R", "F", "D", "L", "B")

    @property
    def top(self) -> str:
        return self.slots[0]

    def slot_of(self, logical_face: str) -> str:
        """Return which physical slot (U/R/F/D/L/B) currently holds `logical_face`."""
        return FACES[self.slots.index(logical_face)]

    def face_at(self, physical_slot: str) -> str:
        """Return which logical face currently sits at `physical_slot`."""
        return self.slots[FACES.index(physical_slot)]

    def rotate(self, rotation: str) -> CubeOrientation:
        """Return new orientation after applying whole-cube rotation (x, y, z, ', 2)."""
        if rotation not in WHOLE_CUBE_ROTATIONS:
            raise ValueError(f"Invalid whole-cube rotation: {rotation!r}")
        # Track the 6 center stickers under the exact same whole-cube permutation.
        fake_cube = "".join(face * 9 for face in self.slots)
        rotated = apply_move(fake_cube, rotation)
        new_slots = tuple(rotated[CENTER_INDICES[slot]] for slot in FACES)
        return CubeOrientation(slots=new_slots)  # type: ignore[arg-type]


def all_orientations() -> list[CubeOrientation]:
    """Enumerate all 24 reachable 3D orientations of a cube."""
    start = CubeOrientation()
    seen: set[CubeOrientation] = {start}
    queue: list[CubeOrientation] = [start]
    while queue:
        cur = queue.pop(0)
        for rot in ("x", "y", "z"):
            nxt = cur.rotate(rot)
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return sorted(seen, key=lambda o: o.slots)


@dataclass
class CubeState:
    """Mutable 3x3x3 cube state tracker in the physical fixture frame."""

    facelets: str = SOLVED_FACELETS
    orientation: CubeOrientation = CubeOrientation()

    def apply_logical_move(self, move: str) -> None:
        """Apply a move named in the cube's original logical frame (U, R, F, D, L, B)."""
        if move[0] in ("x", "y", "z"):
            self.apply_reorientation(move)
            return
        physical_face = self.orientation.slot_of(move[0])
        suffix = move[1:]
        self.facelets = apply_move(self.facelets, f"{physical_face}{suffix}")

    def apply_physical_top_turn(self, top_move: str) -> None:
        """Apply a physical turn on the TOP (U) layer of the fixture ('U', \"U'\", 'U2')."""
        if top_move not in ("U", "U'", "U2"):
            raise ValueError(f"Expected top-layer move U, U', or U2; got {top_move!r}")
        self.facelets = apply_move(self.facelets, top_move)

    def apply_reorientation(self, rotation: str) -> None:
        """Apply a physical whole-cube reorientation in the fixture (x, y, z, ', 2)."""
        self.facelets = apply_move(self.facelets, rotation)
        self.orientation = self.orientation.rotate(rotation)

    def is_solved(self) -> bool:
        return is_solved_any_orientation(self.facelets)

    def to_kociemba_string(self) -> str:
        """Return facelets relabeled to current physical centers (U, R, F, D, L, B)."""
        return normalize_to_centers(self.facelets)


def permutation_parity(perm: list[int]) -> int:
    """Return 0 for even permutation, 1 for odd permutation."""
    visited = [False] * len(perm)
    parity = 0
    for i in range(len(perm)):
        if not visited[i]:
            cycle_len = 0
            cur = i
            while not visited[cur]:
                visited[cur] = True
                cur = perm[cur]
                cycle_len += 1
            if cycle_len > 1:
                parity ^= (cycle_len - 1) & 1
    return parity


def check_cubie_invariants(facelets: str) -> tuple[bool, str]:
    """Validate 54-char facelet string against all 3x3x3 Rubik's cube group invariants."""
    if len(facelets) != 54:
        return False, f"Expected 54 facelets, got {len(facelets)}"
    if any(ch not in FACES for ch in facelets):
        bad = sorted(set(facelets) - set(FACES))
        return False, f"Invalid face characters: {bad}"
    counts = {f: facelets.count(f) for f in FACES}
    if any(c != 9 for c in counts.values()):
        return False, f"Each face must appear 9 times, got {counts}"
    centers = [facelets[CENTER_INDICES[f]] for f in FACES]
    if centers != list(FACES):
        return False, f"Centers must be {list(FACES)}, got {centers}"

    # Verify edges
    edge_lookup: dict[tuple[str, str], tuple[int, int]] = {}
    for idx, (_name, _slots, (ca, cb)) in enumerate(EDGE_SLOTS):
        edge_lookup[(ca, cb)] = (idx, 0)
        edge_lookup[(cb, ca)] = (idx, 1)

    edge_perm: list[int] = []
    edge_flip_sum = 0
    seen_edges: set[int] = set()
    for slot_name, (ia, ib), _ in EDGE_SLOTS:
        pair = (facelets[ia], facelets[ib])
        if pair not in edge_lookup:
            return False, f"Invalid edge colors {pair} at slot {slot_name}"
        cubie_id, flip = edge_lookup[pair]
        if cubie_id in seen_edges:
            return False, f"Duplicate edge cubie {EDGE_SLOTS[cubie_id][0]}"
        seen_edges.add(cubie_id)
        edge_perm.append(cubie_id)
        edge_flip_sum += flip

    if edge_flip_sum % 2 != 0:
        return False, "Edge orientation parity error (odd number of flipped edges)"

    # Verify corners
    corner_lookup: dict[tuple[str, str, str], tuple[int, int]] = {}
    for idx, (_name, _slots, (c0, c1, c2)) in enumerate(CORNER_SLOTS):
        corner_lookup[(c0, c1, c2)] = (idx, 0)
        corner_lookup[(c2, c0, c1)] = (idx, 1)
        corner_lookup[(c1, c2, c0)] = (idx, 2)

    corner_perm: list[int] = []
    corner_twist_sum = 0
    seen_corners: set[int] = set()
    for slot_name, (i0, i1, i2), _ in CORNER_SLOTS:
        triple = (facelets[i0], facelets[i1], facelets[i2])
        if triple not in corner_lookup:
            return False, f"Invalid corner colors {triple} at slot {slot_name}"
        cubie_id, twist = corner_lookup[triple]
        if cubie_id in seen_corners:
            return False, f"Duplicate corner cubie {CORNER_SLOTS[cubie_id][0]}"
        seen_corners.add(cubie_id)
        corner_perm.append(cubie_id)
        corner_twist_sum += twist

    if corner_twist_sum % 3 != 0:
        return False, "Corner twist parity error (sum of corner twists not divisible by 3)"

    if permutation_parity(edge_perm) != permutation_parity(corner_perm):
        return False, "Permutation parity error (edge and corner swap parities disagree)"

    return True, "Valid solvable 3x3x3 cube state"
