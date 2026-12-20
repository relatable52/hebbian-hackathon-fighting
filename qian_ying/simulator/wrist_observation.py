"""RGB-only wrist camera observations and approximate calibrated planar key tracking."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

if __package__:
    from .key_sim import camera_snapshot, mujoco
else:
    from key_sim import camera_snapshot, mujoco

# Measured fixture dimensions in the robot base frame. Replace these values
# with the surveyed platform coordinates when deploying to the physical arm.
PLATFORM_BOUNDS_M = (.190, .360, -.070, .070)
PLATFORM_TOP_M = .035
KEY_THICKNESS_M = .004


def components(mask):
    """Connected bright-pixel regions at the downsampled image resolution."""
    remaining = set(zip(*np.nonzero(mask)))
    while remaining:
        region = [remaining.pop()]
        for row, col in region:
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0),
                           (1, 1), (-1, 1), (1, -1), (-1, -1)):
                neighbor = (row + dy, col + dx)
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    region.append(neighbor)
        if len(region) > 20:
            yield np.asarray(region)


def fit_blade_axis(longitudinal, transverse, along, across, length):
    """Estimate heading from the straight blade edge of the visible key.

    The irregular teeth and broad bow bias a whole-silhouette PCA angle.
    Sample both blade boundaries and use the straighter one when visible.
    The projection still assumes a flat key on the calibrated table.
    """
    fraction = (along - along.min()) / length
    boundaries = []
    bins = np.linspace(.38, .93, 12)
    for low, high in zip(bins[:-1], bins[1:]):
        selected = (fraction >= low) & (fraction < high)
        if selected.sum() >= 4:
            boundaries.append((along[selected].mean(),
                               np.quantile(across[selected], .04),
                               np.quantile(across[selected], .96)))
    if len(boundaries) < 6:
        return longitudinal, "coarse_silhouette", None

    boundaries = np.asarray(boundaries)
    fits = []
    for side in (1, 2):
        slope, intercept = np.polyfit(boundaries[:, 0], boundaries[:, side], 1)
        error = boundaries[:, side] - (slope * boundaries[:, 0] + intercept)
        fits.append((float(np.sqrt(np.mean(error**2))), float(slope)))
    residual, slope = min(fits)
    if residual > .001 or abs(slope) > .35:
        return longitudinal, "coarse_silhouette", residual
    axis = longitudinal + slope * transverse
    return axis / np.linalg.norm(axis), "straight_blade_edge_fit", residual


def locate_key_rgb(rgb, camera_position, camera_rotation, fovy, top_z, bounds):
    """Project bright neutral RGB pixels onto the calibrated tabletop plane.

    This is a coarse estimator for the pictured silver key on the blue stand.
    Its only image input is the wrist RGB frame; no simulator depth, object
    segmentation, poses or contact labels are used.
    """
    height, width = rgb.shape[:2]
    pixels = rgb[::2, ::2, :3].astype(float)
    row, col = np.indices(pixels.shape[:2])
    focal = height / (2 * np.tan(np.deg2rad(fovy / 2)))
    directions = np.stack(((2 * col - (width - 1) / 2) / focal,
                           -((2 * row - (height - 1) / 2) / focal),
                           -np.ones_like(row)), axis=-1) @ camera_rotation.T
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (top_z - camera_position[2]) / directions[:, :, 2]
        world = camera_position + directions * depth[:, :, None]
    x0, x1, y0, y1 = bounds
    mask = (
        (pixels.min(axis=2) > 105) & (np.ptp(pixels, axis=2) < 60)
        & (depth > 0) & (depth < 0.75)
        & (world[:, :, 0] > x0 - .040) & (world[:, :, 0] < x1 + .010)
        & (world[:, :, 1] > y0 - .010) & (world[:, :, 1] < y1 + .010)
    )

    candidates = []
    for region in components(mask):
        points = world[region[:, 0], region[:, 1], :2]
        center = points.mean(axis=0)
        _, _, axes = np.linalg.svd(points - center, full_matrices=False)
        longitudinal, transverse = axes
        along, across = points @ longitudinal, points @ transverse
        length, width_estimate = np.ptp(along), np.ptp(across)
        if not (.055 <= length <= .115 and .015 <= width_estimate <= .065):
            continue
        near = across[along <= along.min() + .25 * length]
        far = across[along >= along.max() - .25 * length]
        if min(len(near), len(far)) < 2:
            continue
        # The broad end is the bow; orient the axis toward the narrow tip.
        if np.ptp(near) < np.ptp(far):
            longitudinal = -longitudinal
            along = -along
        bow = along <= along.min() + .30 * length
        bow_points = points[bow]
        bow_across = bow_points @ transverse
        center_across = (bow_across.min() + bow_across.max()) / 2
        origin = longitudinal * ((along.min() + along.max()) / 2) + transverse * center_across
        head = longitudinal * (along.min() + .016) + transverse * center_across
        confidence = "approximate" if length >= .073 and width_estimate >= .021 else "partially_visible"
        blade_direction, orientation_quality, edge_residual = fit_blade_axis(
            longitudinal, transverse, along, across, length
        )
        candidates.append((len(region), {
            "estimate_source": "wrist_rgb_table_plane_projection",
            "quality": confidence,
            "key_body_xyz_m": [*origin.tolist(), top_z - .002],
            "head_xyz_m": [*head.tolist(), top_z],
            "blade_direction_xy": blade_direction.tolist(),
            "yaw_deg_estimate": float(np.degrees(np.arctan2(blade_direction[1], blade_direction[0]))),
            "orientation_quality": orientation_quality,
            "blade_edge_fit_residual_m": edge_residual,
            "visible_length_m": float(length),
            "visible_width_m": float(width_estimate),
            "visible_bow_overhang_m": float(x0 - bow_points[:, 0].min()),
        }))
    if not candidates:
        return {"estimate_source": "wrist_rgb_table_plane_projection", "quality": "not_detected"}
    return max(candidates, key=lambda item: item[0])[1]


class WristCamera:
    """One RGB camera rigidly attached to the nominal SO-101 camera board."""

    name = "arm_wrist"

    def __init__(self, model):
        self.renderer = mujoco.Renderer(model, height=480, width=640)
        self.fovy = float(model.camera(self.name).fovy[0])
        self.visual_options = mujoco.MjvOption()
        # Hide frame/site markers and invisible physics collision proxies.
        self.visual_options.sitegroup[:] = 0
        self.visual_options.geomgroup[3] = 0
        self.metadata = {}

    def capture(self, model, data, *, estimate_on_plane=True):
        snapshot = camera_snapshot(model, data)
        self.renderer.update_scene(snapshot, camera=self.name, scene_option=self.visual_options)
        rgb = self.renderer.render().copy()
        camera = snapshot.camera(self.name)
        rotation = camera.xmat.reshape(3, 3)
        estimate = (
            locate_key_rgb(rgb, camera.xpos, rotation, self.fovy,
                           PLATFORM_TOP_M + KEY_THICKNESS_M, PLATFORM_BOUNDS_M)
            if estimate_on_plane else
            {"estimate_source": "wrist_rgb_table_plane_projection", "quality": "disabled_after_gripper_closure"}
        )
        self.metadata = {
            "camera_id": "wrist",
            "size_px": [rgb.shape[1], rgb.shape[0]],
            "camera_position_from_forward_kinematics_m": camera.xpos.tolist(),
            "camera_rotation_from_forward_kinematics": rotation.tolist(),
            "vertical_fov_deg": self.fovy,
            "key_estimate": estimate,
        }
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="PNG")
        return [buffer.getvalue()]

    def close(self):
        self.renderer.close()
