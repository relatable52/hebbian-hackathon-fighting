"""Wrist-RGB estimates for the lock and a held key; no physics-state queries."""
from __future__ import annotations

import numpy as np

from .wrist_observation import components

# A tape-measure estimate from the 90 mm key held near the outside of its bow.
# The tip estimate is refined with the observed tip pixel, not a simulator site.
DEFAULT_TIP_OFFSET_TOOL_M = np.array([.015, 0., .085])


def update_slot_consensus(samples, detection, height):
    """Update the fixed lock pose using clear, full-opening observations."""
    extent = detection.get("visible_slot_extent_m")
    full = (detection.get("quality") == "visible_slot_candidate" and extent is not None
            and .019 <= extent[0] <= .026 and .002 <= extent[1] <= .007)
    if not full or (height is not None and height <= .022):
        return None
    samples.append(detection)
    del samples[:-12]
    points = np.asarray([x["slot_xyz_estimate_m"] for x in samples])
    center = np.median(points, axis=0)
    close = np.linalg.norm(points-center, axis=1) < .004
    inliers = [entry for entry, keep in zip(samples, close) if keep]
    if not inliers:
        return None
    axes = np.asarray([x["slot_long_axis_xy_estimate"] for x in inliers])
    axes *= np.where(axes @ axes[0] < 0., -1., 1.)[:, None]
    direction = axes.mean(axis=0)
    direction /= np.linalg.norm(direction)
    return {**inliers[-1], "slot_xyz_estimate_m": np.median(points[close], axis=0).tolist(),
            "slot_long_axis_xy_estimate": direction.tolist(), "confirming_wrist_observations": len(inliers),
            "source": "consensus_of_clear_wrist_slot_observations"}


def project_pixel(pixel, camera_position, camera_rotation, fovy, image_shape):
    h, w = image_shape[:2]
    focal = h / (2 * np.tan(np.deg2rad(fovy / 2)))
    col, row = pixel
    ray = np.array([(col - (w - 1) / 2) / focal, -(row - (h - 1) / 2) / focal, -1.])
    direction = camera_rotation @ ray
    return camera_position, direction / np.linalg.norm(direction)


def project_world(point, camera_position, camera_rotation, fovy, image_shape):
    h, w = image_shape[:2]
    focal = h / (2 * np.tan(np.deg2rad(fovy / 2)))
    x, y, z = camera_rotation.T @ (point - camera_position)
    if z >= -1e-6:
        return None
    return np.array([w / 2 + focal * x / -z, h / 2 - focal * y / -z])


def locate_lock_rgb(rgb, camera_position, camera_rotation, fovy, top_z, bounds):
    """Project observed red housing and dark slot onto the surveyed top plane."""
    h, w = rgb.shape[:2]
    pixels = rgb[::2, ::2, :3].astype(float)
    row, col = np.indices(pixels.shape[:2])
    focal = h / (2 * np.tan(np.deg2rad(fovy / 2)))
    rays = np.stack(((2 * col - (w - 1) / 2) / focal,
                     -(2 * row - (h - 1) / 2) / focal, -np.ones_like(row)), axis=-1) @ camera_rotation.T
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (top_z - camera_position[2]) / rays[:, :, 2]
        world = camera_position + depth[:, :, None] * rays
    x0, x1, y0, y1 = bounds
    plane = ((depth > 0) & (depth < .60) & (world[:, :, 0] > x0) & (world[:, :, 0] < x1)
             & (world[:, :, 1] > y0) & (world[:, :, 1] < y1))
    r, g, b = pixels.transpose(2, 0, 1)
    red = plane & (r > 45) & (r > 1.25 * g + 12) & (r > 1.1 * b + 10)
    red_points = world[red, :2]
    if len(red_points) < 45:
        return {"quality": "not_detected", "source": "wrist_rgb"}
    # Fit the visible red housing to its known long/short sides in plane space.
    # Percentile bounds suppress isolated red reflections.
    _, _, axes = np.linalg.svd(red_points - red_points.mean(axis=0), full_matrices=False)
    along, across = red_points @ axes[0], red_points @ axes[1]
    left, right = np.percentile(along, (3, 97))
    bottom, top = np.percentile(across, (3, 97))
    length, width = right - left, top - bottom
    if not (.025 <= length <= .160 and .007 <= width <= .100):
        return {"quality": "partial_red_housing", "source": "wrist_rgb", "red_pixels": int(red.sum())}
    center = axes[0] * ((left + right) / 2) + axes[1] * ((bottom + top) / 2)
    local = world[:, :, :2] - center
    a = local @ axes[0]
    b_plane = local @ axes[1]
    dark = plane & ~red & (pixels.mean(axis=2) < 90) & (np.abs(a) < .022) & (np.abs(b_plane) < .016)
    candidates = []
    for region in components(dark):
        pts = world[region[:, 0], region[:, 1], :2]
        if len(pts) < 20:
            continue
        avg = pts.mean(axis=0)
        _, _, directions = np.linalg.svd(pts - avg, full_matrices=False)
        extent = np.ptp((pts - avg) @ directions.T, axis=0)
        if .007 <= extent[0] <= .036 and .001 <= extent[1] <= .014 and extent[0] >= 1.6 * extent[1]:
            candidates.append((np.linalg.norm(avg - center), avg, directions[0], extent))
    if candidates:
        _, slot, axis, slot_extent = min(candidates, key=lambda c: c[0])
        quality = "visible_slot_candidate"
    else:
        slot, axis, quality = center, axes[0], "housing_center_estimate"
        slot_extent = None
    point = np.r_[slot, top_z]
    px = project_world(point, camera_position, camera_rotation, fovy, rgb.shape)
    return {"quality": quality, "source": "wrist_rgb_and_surveyed_lock_top_plane",
            "slot_xyz_estimate_m": point.tolist(), "slot_long_axis_xy_estimate": axis.tolist(),
            "slot_pixel_estimate": None if px is None else px.tolist(),
            "visible_slot_extent_m": None if slot_extent is None else slot_extent.tolist(),
            "visible_housing_extent_m": [float(length), float(width)],
            "housing_center_estimate_m": [*center.tolist(), top_z]}


def held_tip_rgb(rgb, tool_position, tool_rotation, camera_position, camera_rotation, fovy,
                 tip_offset=DEFAULT_TIP_OFFSET_TOOL_M):
    """Find a visible silver tip near the calibrated grasp and intersect its ray
    with the nominal protrusion radius, an approximate monocular depth prior.
    """
    nominal = tool_position + tool_rotation @ tip_offset
    px = project_world(nominal, camera_position, camera_rotation, fovy, rgb.shape)
    if px is None:
        return {"quality": "tip_out_of_view", "source": "nominal_grip_calibration"}
    h, w = rgb.shape[:2]
    rows, cols = np.indices((h, w))
    neutral = (rgb.min(axis=2) > 105) & (np.ptp(rgb.astype(float), axis=2) < 50)
    jaw_px = project_world(tool_position, camera_position, camera_rotation, fovy, rgb.shape)
    distal_candidates = []
    if jaw_px is not None:
        direction = px - jaw_px
        length = np.linalg.norm(direction)
        if length > 10:
            along_axis = direction / length
            across_axis = np.array([-along_axis[1], along_axis[0]])
            relative = np.stack((cols-jaw_px[0], rows-jaw_px[1]), axis=-1)
            along = relative @ along_axis
            across = relative @ across_axis
            corridor = neutral & (along > .42*length) & (along < 1.50*length) & (np.abs(across) < .27*length)
            for region in components(corridor):
                pixels = region[:, ::-1]
                longitudinal = (pixels - jaw_px) @ along_axis
                lateral = (pixels - jaw_px) @ across_axis
                if np.ptp(longitudinal) < .24*length or np.ptp(lateral) > .30*length:
                    continue
                # The distal silhouette endpoint is stronger evidence than a
                # bright pixel near the nominal tip, which may lie mid-blade.
                end = longitudinal >= np.percentile(longitudinal, 98) - 1.5
                distal_candidates.append((np.ptp(longitudinal), pixels[end].mean(axis=0)))
    neighborhood = ((cols - px[0]) ** 2 + (rows - px[1]) ** 2 < 43 ** 2)
    points = np.argwhere(neutral & neighborhood)
    if len(points) < 5 and not distal_candidates:
        return {"quality": "tip_not_detected", "source": "wrist_rgb", "nominal_tip_xyz_m": nominal.tolist()}
    if distal_candidates:
        _, nearest = max(distal_candidates, key=lambda item: item[0])
        tip_detection = "distal_blade_silhouette"
    else:
        distance = np.linalg.norm(points[:, ::-1] - px, axis=1)
        nearest = points[distance <= distance.min() + 2.5, ::-1].mean(axis=0)
        if distance.min() > 30:
            return {"quality": "tip_not_detected", "source": "wrist_rgb", "nominal_tip_xyz_m": nominal.tolist()}
        tip_detection = "near_nominal_pixel"
    origin, direction = project_pixel(nearest, camera_position, camera_rotation, fovy, rgb.shape)
    relative = origin - tool_position
    radius = float(np.linalg.norm(tip_offset))
    b = relative @ direction
    disc = b*b - (relative @ relative - radius*radius)
    if disc < 0:
        return {"quality": "pixel_only", "source": "wrist_rgb", "tip_pixel": nearest.tolist()}
    candidates = [origin + depth*direction for depth in (-b - np.sqrt(disc), -b + np.sqrt(disc)) if depth > 0]
    if not candidates:
        return {"quality": "pixel_only", "source": "wrist_rgb", "tip_pixel": nearest.tolist()}
    estimate = min(candidates, key=lambda point: np.linalg.norm(point - nominal))
    return {"quality": "approximate_visible_tip", "source": "wrist_rgb_and_calibrated_key_protrusion",
            "tip_pixel": nearest.tolist(), "tip_xyz_estimate_m": estimate.tolist(),
            "tip_detection": tip_detection, "nominal_protrusion_m": radius}
