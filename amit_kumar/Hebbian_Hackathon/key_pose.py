#!/usr/bin/env python3
"""Locate a single overhanging key in a stationary camera image. No motor access."""

import argparse
import base64
import json
import math
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def key_geometry(points):
    """Fit the shaft direction and the centre of the broad end, in input units."""
    # PCA alone cannot distinguish the ends. Measure the width profile in
    # strips along the major axis. Tooth tips occupy only part of a strip.
    axis = cv.PCACompute(points, mean=None)[1][0]
    normal = np.array([-axis[1], axis[0]])
    along, across = points @ axis, points @ normal
    length = np.ptp(along)
    if length <= 0:
        return None
    bins = np.minimum(15, ((along - along.min()) * 16 / length).astype(int))
    strips = [across[bins == i] for i in range(16)]
    if any(len(strip) < 2 for strip in strips):
        return None
    widths = np.array([np.ptp(strip) for strip in strips])
    midpoints = np.array([(strip.min() + strip.max()) / 2 for strip in strips])
    if np.median(widths[:4]) > np.median(widths[-4:]):
        axis, along, widths = -axis, -along, widths[::-1]
        midpoints = midpoints[::-1]
    head_width = np.median(widths[-3:])
    shaft_width = np.median(widths[1:9])
    if not (0.23 < head_width / length < 0.56
            and 0.045 < shaft_width / length < 0.26
            and 1.65 < head_width / shaft_width < 5.0):
        return None
    # A key must widen abruptly near one end and stay wide there.
    wide = widths > (head_width + shaft_width) / 2
    if wide[:9].any() or not wide[12:15].all() or widths.max() > 1.45 * head_width:
        return None
    # The front of the stand can merge into the neck. On this key the
    # head takes up about 30% of the length. Use the free end to centre
    # the pinch and ignore excess width caused by the stand.
    neck = max(11, int(np.argmax(wide)))
    head_start = along.min() + length * neck / 16
    offset = np.median(midpoints[-3:])
    centre = axis * ((head_start + along.max()) / 2) + normal * offset
    tip = axis * along.min() + normal * offset
    edges = np.array([centre - normal * head_width / 2, centre + normal * head_width / 2])
    return dict(head=centre, tip=tip, edges=edges, length=length, width=head_width)


def detect(image, roi=None):
    height, width = image.shape[:2]
    x, y, w, h = roi or (0, 0, width, height)
    if min(x, y) < 0 or min(w, h) < 1 or x+w > width or y+h > height:
        raise ValueError("The search rectangle must lie inside the image.")
    grey = cv.cvtColor(image[y:y+h, x:x+w], cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(grey, (5, 5), 0)
    # The same metal key can appear dark or almost white. Close small
    # breaks in the edges instead of thresholding the colour of the metal.
    candidates = []
    for threshold in (40, 25, 60):
        edges = cv.Canny(blur, threshold, 2 * threshold)
        mask = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for c in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            left, top, cw, ch = cv.boundingRect(c)
            if left <= 1 or top <= 1 or left+cw >= w-1 or top+ch >= h-1:
                continue
            if max(cw, ch) < 70 or cv.contourArea(c) < 500:
                continue
            solidity = cv.contourArea(c) / cv.contourArea(cv.convexHull(c))
            if not 0.55 < solidity < 0.93:
                continue
            contour = c[:, 0, :].astype(float) + [x, y]
            fit = key_geometry(contour)
            # Reject small cable and fixture details. The low-resolution
            # wrist stream covers a much smaller field than the webcam.
            if fit is not None and fit["length"] >= (70 if max(width, height) <= 320 else 100):
                candidates.append((fit, contour))
    if not candidates:
        raise ValueError("No clear key outline. Include the full blade and head with a margin.")
    fit, contour = candidates[0]
    for other, _ in candidates[1:]:
        if any(np.linalg.norm(other[p] - fit[p]) > 0.10 * fit["length"] for p in ("head", "tip")):
            raise ValueError("Ambiguous key outlines. Narrow the search rectangle or retake the photo.")
    return fit, contour


def detect_simulated(image):
    """Separate the teal test key from the grey support even at the neck."""
    b, g, r = cv.split(image.astype(np.int16))
    mask = ((b-r > 32) & (g-r > 32)).astype(np.uint8)
    candidates = []
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        if cv.contourArea(c) < 500:
            continue
        x, y, w, h = cv.boundingRect(c)
        if min(x, y, image.shape[1]-x-w, image.shape[0]-y-h) < 2:
            raise ValueError("Clipped key.")
        contour = c[:, 0, :].astype(float)
        fit = key_geometry(contour)
        if fit is not None:
            candidates.append((fit, contour))
    if len(candidates) != 1:
        raise ValueError("Expected one complete teal simulation key.")
    return candidates[0]


def detect_wrist(image):
    """Oblique SO-101 view with the grey key pointing right on a blue stand."""
    # The blade looks shorter at this angle, so the upright head edges
    # can bias the PCA axis. Measure the silhouette in image columns.
    mask = ((np.ptp(image, axis=2) < 28) & (image.max(axis=2) < 145)).astype(np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    height, width = mask.shape
    candidates = []
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        x, y, w, h = cv.boundingRect(c)
        if min(x, y, width-x-w, height-y-h) < 3 or w < 65 or not 0.4 < h/w < 0.85:
            continue
        # Use the exterior for width measurement. The ring hole is inside it.
        filled = np.zeros((h, w), np.uint8)
        cv.drawContours(filled, [c], -1, 1, cv.FILLED, offset=(-x, -y))
        widths = filled.sum(axis=0)
        head = np.flatnonzero(widths >= 0.65*h)
        if len(head) < 3:
            continue
        start, end = head[[0, -1]]
        if start > 0.16*w or not 0.20*w < end-start < 0.44*w or np.max(np.diff(head)) > 2:
            continue
        blade = widths[round(0.50*w):round(0.93*w)]
        if not 0.15 < np.median(blade)/h < 0.5 or np.min(blade) < 0.1*h:
            continue
        centre = np.array([x+(start+end)/2, y+np.median(np.nonzero(filled[:, start:end+1])[0])])
        tip = np.array([x+w-1, y+np.median(np.nonzero(filled[:, -4:])[0])])
        if abs(tip[1]-centre[1]) > 0.36*(tip[0]-centre[0]):
            continue
        # This key has a hole near the free end. Suggest a point partway
        # toward the neck for visual inspection. This does not test pad fit.
        pinch = np.array([x+start+0.70*(end-start), centre[1]])
        edges = np.array([[centre[0], y], [centre[0], y+h-1]])
        fit = dict(head=centre, tip=tip, edges=edges, width=h-1, length=w-1, pinch=pinch)
        candidates.append((fit, c[:, 0, :].astype(float)))
    if len(candidates) != 1:
        raise ValueError(f"Found {len(candidates)} wrist candidates. Expected one grey key pointing right.")
    return candidates[0]


def describe(fit, grasp="faces"):
    direction = fit["tip"] - fit["head"]
    return {
        **({"pinch_candidate": fit["pinch"].round(2).tolist()} if "pinch" in fit else {}),
        "head": fit["head"].round(2).tolist(),
        "blade_tip_estimate": fit["tip"].round(2).tolist(),
        "head_to_tip_deg": round(math.degrees(math.atan2(direction[1], direction[0])), 2),
        "head_edges" if grasp == "faces" else "jaw_edges": fit["edges"].round(2).tolist(),
        "head_width": round(float(fit["width"]), 2),
        "length": round(float(fit["length"]), 2),
    }


def plane_transform(size, calibration):
    """Fit a pixel-to-base homography and test it on an independent point."""
    if not isinstance(calibration, dict) or calibration.get("image_size") != list(size):
        raise ValueError("Calibration must match this camera's [width, height].")
    points = np.asarray(calibration.get("points"), dtype=float)
    check = np.asarray(calibration.get("check"), dtype=float)
    z = calibration.get("key_top_z_mm")
    if (points.ndim != 2 or points.shape[1] != 4 or len(points) < 4
            or check.shape != (4,) or not np.isfinite(points).all() or not np.isfinite(check).all()
            or not isinstance(z, (int, float)) or not math.isfinite(z)):
        raise ValueError("Supply key_top_z_mm, at least four [u,v,X,Y] points and a separate check point.")
    pixels = points[:, :2].copy()
    reference = np.vstack([points, check])
    if (np.any(reference[:, :2] < 0) or np.any(reference[:, :2] >= size)
            or len(np.unique(reference[:, :2], axis=0)) != len(reference)
            or len(np.unique(reference[:, 2:], axis=0)) != len(reference)):
        raise ValueError("Use distinct calibration and check points inside the image.")
    hull = cv.convexHull(pixels.astype(np.float32))
    if cv.pointPolygonTest(hull, tuple(check[:2]), False) <= 0:
        raise ValueError("Put the independent check point inside the calibration region.")
    transform, _ = cv.findHomography(pixels, points[:, 2:].copy())
    if transform is None or not np.isfinite(transform).all() or np.linalg.matrix_rank(transform) < 3:
        raise ValueError("Degenerate calibration. Spread the points around the pickup area.")
    depth = pixels @ transform[2, :2] + transform[2, 2]
    if depth.min() <= 0 <= depth.max():
        raise ValueError("Invalid perspective across the pickup area.")

    xy = cv.perspectiveTransform(reference[:, None, :2].copy(), transform)[:, 0, :]
    errors = np.linalg.norm(xy - reference[:, 2:], axis=1)
    if not np.isfinite(errors).all() or errors.max() > 1.0:
        raise ValueError("Plane calibration error exceeds 1 mm. Check the wrist pose and references.")
    return transform, hull, float(errors.max())


def calibrated_pose(contour, size, calibration, grasp="faces"):
    """Map the entire contour to the key's top plane before fitting its axis."""
    transform, hull, error = plane_transform(size, calibration)
    if any(cv.pointPolygonTest(hull, tuple(p), False) < 0 for p in contour):
        raise ValueError("Key lies outside the calibrated region.")
    fit = key_geometry(cv.perspectiveTransform(contour[:, None, :], transform)[:, 0, :])
    if fit is None:
        raise ValueError("Rectified silhouette does not match the key.")
    result = describe(fit, grasp)
    result["key_top_z_mm"] = calibration["key_top_z_mm"]
    result["max_reference_error_mm"] = round(error, 3)
    return result


def diagnostic(image, contour, fit, path, grasp):
    """Show the blade direction and the selected pinch on the head."""
    def point(p):
        return tuple(np.rint(p).astype(int))

    output = image.copy()
    cv.polylines(output, [contour.astype(np.int32)], True, (100, 245, 90), 1, cv.LINE_AA)
    centre = point(fit.get("pinch", fit["head"]))
    cv.arrowedLine(output, centre, point(fit["tip"]), (255, 200, 0), 2, cv.LINE_AA)
    orange = (0, 115, 255)
    if grasp == "faces":
        # Both fingers contact the same XY location at different heights.
        radius = max(5, round(fit["width"] * 0.16))
        direction = (fit["tip"] - fit["head"]) / np.linalg.norm(fit["tip"] - fit["head"])
        start = point(fit["head"] - direction * fit["length"] * 0.30)
        end = point(fit["head"] - direction * radius)
        cv.arrowedLine(output, start, end, orange, 2, cv.LINE_AA, tipLength=0.35)
        cv.circle(output, centre, radius, orange, 2, cv.LINE_AA)
    else:
        edge1, edge2 = map(point, fit["edges"])
        cv.line(output, edge1, edge2, orange, 2, cv.LINE_AA)
        for p in (edge1, edge2):
            cv.circle(output, p, 4, orange, -1, cv.LINE_AA)
    cv.circle(output, centre, 3, (30, 0, 195), -1, cv.LINE_AA)
    if not cv.imwrite(str(path), output):
        raise ValueError(f"Could not write {path}.")


def wrist_worker():
    """Process one in-memory JPEG per line for the RUA Python environment."""
    print("READY", flush=True)
    for line in sys.stdin.buffer:
        try:
            encoded = np.frombuffer(base64.b64decode(line.strip(), validate=True), np.uint8)
            image = cv.imdecode(encoded, cv.IMREAD_COLOR)
            if image is None or image.shape[:2] != (240, 320):
                raise ValueError("Expected one 320 by 240 wrist frame.")
            fit = describe(detect_wrist(image)[0])
            result = dict(head=fit["head"], width=fit["head_width"], length=fit["length"],
                          angle=fit["head_to_tip_deg"], image_size=[320, 240])
        except (cv.error, ValueError) as exc:
            result = {"error": str(exc)}
        print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--grasp", choices=["faces", "edges"], default="faces")
    detectors = parser.add_mutually_exclusive_group()
    detectors.add_argument("--sim-teal", action="store_true", help="Teal MuJoCo test key only")
    detectors.add_argument("--wrist-grey", action="store_true",
                        help="Pixel check for a grey key pointing right on the blue stand")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--plane", type=Path, help="Calibration JSON for this exact wrist view and key height")
    parser.add_argument("--overlay", type=Path, help="Write a diagnostic image with proposed jaw contacts")
    args = parser.parse_args()
    image = cv.imread(str(args.image))
    if image is None:
        parser.error("Cannot read the image.")
    try:
        if args.wrist_grey and (args.roi or args.plane or args.grasp != "faces"):
            parser.error("--wrist-grey supports full-frame face pinch diagnostics in pixels only.")
        if args.sim_teal:
            if args.roi:
                parser.error("--sim-teal uses the full simulated frame.")
            fit, contour = detect_simulated(image)
        else:
            fit, contour = detect_wrist(image) if args.wrist_grey else detect(image, args.roi)
        result = {"grasp": args.grasp, "image_px": describe(fit, args.grasp)}
        if args.overlay:
            if args.overlay.resolve() == args.image.resolve():
                parser.error("Use a separate file for the overlay.")
            diagnostic(image, contour, fit, args.overlay, args.grasp)
        if args.plane:
            calibration = json.loads(args.plane.read_text())
            result["base_mm"] = calibrated_pose(contour, image.shape[1::-1], calibration, args.grasp)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, TypeError, cv.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    if sys.argv[1:] == ["--wrist-worker"]:
        wrist_worker()
    else:
        main()
