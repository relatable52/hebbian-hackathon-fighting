#!/usr/bin/env python3
"""Make a plane JSON from a stationary photo of key-calibration.pdf. No robot access."""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2 as cv

from key_pose import plane_transform


def card(size, origin, centres):
    """Assumes A->B parallel to base +X and A->D parallel to base +Y."""
    x, y, z = origin
    offsets = [(0, 0), (100, 0), (100, 60), (0, 60), (28, 36)]
    rows = [[u, v, x+dx, y+dy] for (u, v), (dx, dy) in zip(centres, offsets, strict=True)]
    return dict(image_size=list(size), key_top_z_mm=z, points=rows[:4], check=rows[4])


def click_centres(image):
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise ValueError("No graphical desktop. Supply the five ring centres with --pixels.")
    window = "Click A B C D E in order | Right-click undoes | Enter saves | Esc cancels"
    scale = max(1, 1000 // image.shape[1])
    enlarged = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
    clicks = []

    def mouse(event, x, y, flags, userdata):
        if event == cv.EVENT_LBUTTONDOWN and len(clicks) < 5:
            clicks.append((x, y))
        if event == cv.EVENT_RBUTTONDOWN and clicks:
            clicks.pop()

    cv.namedWindow(window)
    cv.setMouseCallback(window, mouse)
    try:
        while True:
            frame = enlarged.copy()
            for letter, (x, y) in zip("ABCDE", clicks):
                cv.drawMarker(frame, (x, y), (0, 100, 255), markerSize=15, thickness=2)
                cv.putText(frame, letter, (x+9, y-6), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2)
            cv.imshow(window, frame)
            key = cv.waitKey(30)
            if key == 27 or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) == 0:
                raise SystemExit("Calibration cancelled.")
            if key in (10, 13) and len(clicks) == 5:
                return [((u+0.5)/scale-0.5, (v+0.5)/scale-0.5) for u, v in clicks]
    finally:
        cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--a-mm", nargs=3, required=True, type=float, metavar=("X", "Y", "Z"),
                        help="Measured base coordinates of ring A, at key top height")
    parser.add_argument("--pixels", nargs=10, type=float, metavar="PX",
                        help="Provide u v for A B C D E instead of clicking in a window")
    parser.add_argument("--out", type=Path, default=Path("plane.json"))
    args = parser.parse_args()
    image = cv.imread(str(args.photo))
    if image is None:
        parser.error("Cannot read the calibration photo.")
    try:
        centres = (list(zip(args.pixels[::2], args.pixels[1::2])) if args.pixels
                   else click_centres(image))
        size = image.shape[1::-1]
        calibration = card(size, args.a_mm, centres)
        _, _, error = plane_transform(size, calibration)
        with args.out.open("x") as stream:
            json.dump(calibration, stream, indent=2, allow_nan=False)
        print(f"Saved {args.out}. Maximum reference error {error:.3f} mm.")
    except (ValueError, OSError, cv.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
