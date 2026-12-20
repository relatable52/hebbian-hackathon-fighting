"""Find the practice lock and its key slot in a camera frame (BGR image).

Pixel-space perception only: no robot motion, calibration or network calls.
Requires opencv-python-headless and numpy.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


# The real slot sits off-centre by about 0.19 disc radii. Other values mean that
# a key, hand or shadow was mistaken for the slot.
SLOT_OFFSET_RANGE = (0.12, 0.27)
RED_SATURATION_PASSES = (140, 105)  # strict first, then a looser pass for dim light


@dataclass(frozen=True)
class LockPose:
    center_px: tuple[float, float]      # centre of the grey disc
    disc_axes_px: tuple[float, float]   # major, minor diameter
    slot_center_px: tuple[float, float]
    slot_angle_deg: float               # image axis, [0, 180), x right / y down
    slot_offset: float                  # signed offset along that axis / disc radius
    slot_aspect: float                  # slot length / width


def _largest(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea, default=None)


def red_body(frame: np.ndarray, min_saturation: int = RED_SATURATION_PASSES[0]) -> np.ndarray | None:
    """Convex hull of the translucent red lock body."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, min_saturation, 40), (6, 255, 255))
    mask |= cv2.inRange(hsv, (168, min_saturation, 40), (180, 255, 255))
    k = max(3, round(min(frame.shape[:2]) / 100)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    contour = _largest(mask)
    if contour is None or cv2.contourArea(contour) < 0.004 * mask.size:
        return None
    return cv2.convexHull(contour)


def find_lock(frame: np.ndarray) -> LockPose | None:
    """Return the lock pose, or None when the disc or slot is not clearly visible."""
    for min_saturation in RED_SATURATION_PASSES:
        hull = red_body(frame, min_saturation)
        pose = None if hull is None else _pose_in_body(frame, hull)
        if pose is not None:
            return pose
    return None


def _pose_in_body(frame: np.ndarray, hull: np.ndarray) -> LockPose | None:
    x, y, w, h = cv2.boundingRect(hull)
    scale = 400 / max(w, h)
    crop = cv2.resize(frame[y:y + h, x:x + w], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    inside = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(inside, [np.round((hull - (x, y)) * scale).astype(np.int32)], 255)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    grey = cv2.inRange(hsv, (0, 0, 70), (180, 90, 255)) & inside
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # Closing bridges the slot so that both disc halves become one blob.
    grey = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    disc = _largest(grey)
    if disc is None:
        return None
    disc = cv2.convexHull(disc)
    if len(disc) < 5:  # fitEllipse needs at least five points
        return None
    (cx, cy), axes, rotation = cv2.fitEllipse(disc)
    minor, major = sorted(axes)
    if not 50 <= major <= 260 or minor / major < 0.35:
        return None
    ellipse_area = math.pi * major * minor / 4
    if not 0.85 <= cv2.contourArea(disc) / ellipse_area <= 1.12:
        return None  # not an ellipse: usually a hand or key covering the disc

    face = np.zeros_like(inside)
    cv2.ellipse(face, ((cx, cy), (axes[0] * 0.92, axes[1] * 0.92), rotation), 255, -1)
    value = hsv[:, :, 2]
    level = np.percentile(value[face > 0], 75)
    dark = ((value < 0.5 * level) & (face > 0)).astype(np.uint8) * 255
    slot = _largest(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    if slot is None or not 0.04 <= cv2.contourArea(slot) / ellipse_area <= 0.40:
        return None
    (sx, sy), (a, b), _ = cv2.minAreaRect(slot)
    length, width = max(a, b), max(min(a, b), 1.0)
    if length / width < 2.0 or length < 0.4 * minor:
        return None
    vx, vy = cv2.fitLine(slot, cv2.DIST_L2, 0, 0.01, 0.01).ravel()[:2]
    angle = math.degrees(math.atan2(vy, vx)) % 180
    ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    offset = ((sx - cx) * ux + (sy - cy) * uy) / (major / 2)
    if not SLOT_OFFSET_RANGE[0] <= abs(offset) <= SLOT_OFFSET_RANGE[1]:
        return None
    return LockPose((x + cx / scale, y + cy / scale), (major / scale, minor / scale),
                    (x + sx / scale, y + sy / scale), angle, float(offset), length / width)


def insertion_heading_deg(pose: LockPose) -> float:
    """Slot direction in [0, 360), from the disc centre towards its longer side."""
    return pose.slot_angle_deg if pose.slot_offset > 0 else pose.slot_angle_deg + 180


def stable_lock(poses: Sequence[LockPose | None], *, min_frames: int = 5,
                max_angle_deg: float = 3.0, max_shift: float = 0.1) -> LockPose | None:
    """Return the middle pose only if recent frames from a still camera agree.

    max_shift is a fraction of the disc diameter. A missed frame counts against agreement.
    """
    recent = list(poses)[-min_frames:]
    if len(recent) < min_frames or any(p is None for p in recent):
        return None
    ref = recent[len(recent) // 2]
    for p in recent:
        turn = (insertion_heading_deg(p) - insertion_heading_deg(ref) + 180) % 360 - 180
        shift = math.dist(p.center_px, ref.center_px) / ref.disc_axes_px[0]
        if abs(turn) > max_angle_deg or shift > max_shift:
            return None
    return ref


def draw(frame: np.ndarray, pose: LockPose | None) -> np.ndarray:
    out = frame.copy()
    if pose is None:
        cv2.putText(out, "no lock pose", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return out
    r = pose.disc_axes_px[0] / 2
    a = math.radians(pose.slot_angle_deg)
    s, c = pose.slot_center_px, pose.center_px
    d = (r * math.cos(a), r * math.sin(a))
    cv2.line(out, (round(s[0] - d[0]), round(s[1] - d[1])), (round(s[0] + d[0]), round(s[1] + d[1])), (0, 255, 0), 2)
    cv2.circle(out, (round(c[0]), round(c[1])), 4, (255, 255, 0), -1)
    cv2.putText(out, f"{pose.slot_angle_deg:.0f}deg off{pose.slot_offset:+.2f}", (12, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return out
