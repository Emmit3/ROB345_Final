"""Calibrated pole geometry and a fit over already-associated sightings."""

import numpy as np

from sim_training.scene.map_solve import CAM_OFFSET, SCENE, ray
from sim_training.scene.pole_camera import FRAME_W


def observe_cylinder(sighting, position, rotation, radius=SCENE["pole_radius_m"],
                     base_height=SCENE["blue_bottom_m"]):
    """Convert a mask sighting to a world bearing and two horizontal center ranges.

    Position is the drone center in world coordinates and rotation maps body rays into world
    coordinates. A pair of silhouette rays constrains a vertical cylinder through its horizontal
    angles, even when those rays point through different elevations.
    """
    camera = np.asarray(position) + rotation @ CAM_OFFSET
    base_ray = rotation @ ray(sighting["u"], sighting["v"])
    base_bearing = np.arctan2(base_ray[1], base_ray[0])
    floor = np.inf
    height = camera[2] - base_height
    if height > 0 and base_ray[2] < -1e-3 and not sighting["clipped"]:
        floor = height / -base_ray[2] * np.linalg.norm(base_ray[:2]) + radius

    width = np.inf
    bearing = base_bearing
    if sighting["width"] is not None:
        u_left, u_right, v = sighting["width"]
        # Other rows can touch the border while this scan line still has both silhouette edges.
        if 2 <= u_left < u_right <= FRAME_W - 2:
            edges = (ray([u_left, u_right], [v, v]) @ rotation.T)[:, :2]
            lengths = np.linalg.norm(edges, axis=1)
            if np.all(lengths > 1e-3):
                a, b = edges / lengths[:, None]
                sin_half_angle = 0.5 * np.linalg.norm(a - b)
                if 1e-3 < sin_half_angle < 1 - 1e-6:
                    width = radius / sin_half_angle
                    bearing = np.arctan2(a[1] + b[1], a[0] + b[0])

    # A full silhouette at a known pole radius provides the center range directly.
    distance = width if np.isfinite(width) else floor
    if not np.isfinite(distance):
        return None
    return dict(cam=camera[:2], bearing=float(bearing), r=float(distance), rf=float(floor),
                rw=float(width), floor_bearing=float(base_bearing))


def point_from_observation(observation):
    bearing = observation["bearing"]
    return observation["cam"] + observation["r"] * np.array([np.cos(bearing), np.sin(bearing)])


def fit_stationary_pole(observations, minimum_baseline=0.08, minimum_span_deg=8.0):
    """Fit one bearing per frame after parallax is sufficient, with no range prior."""
    if len(observations) < 4:
        return None
    cameras = np.array([o["cam"] for o in observations])
    bearings = np.unwrap([o["bearing"] for o in observations])
    if (np.linalg.norm(np.ptp(cameras, axis=0)) < minimum_baseline
            or np.ptp(bearings) < np.radians(minimum_span_deg)):
        return None
    directions = np.column_stack([np.cos(bearings), np.sin(bearings)])
    normals = np.column_stack([-directions[:, 1], directions[:, 0]])
    offsets = np.sum(normals * cameras, axis=1)
    point = np.linalg.lstsq(normals, offsets, rcond=None)[0]
    # Huber weights limit the influence of a spurious bearing, with distances converting
    # linear residuals to angular ones so close and distant views use the same threshold.
    for _ in range(3):
        distances = np.maximum(np.linalg.norm(point - cameras, axis=1), 0.1)
        errors = np.abs(normals @ point - offsets) / distances
        weights = np.sqrt(np.minimum(1.0, np.radians(3.0) / np.maximum(errors, 1e-9))) / distances
        point = np.linalg.lstsq(weights[:, None] * normals, weights * offsets, rcond=None)[0]

    forward = np.sum(directions * (point - cameras), axis=1)
    if np.any(forward <= 0):
        return None
    angles = np.degrees(np.arctan2(normals @ point - offsets, forward))
    return dict(p=point, views=len(observations), bearing_rms_deg=float(np.sqrt(np.mean(angles ** 2))))
