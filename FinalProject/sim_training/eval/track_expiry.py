"""Experimental negative-observation handling for the CBF's Kalman tracker."""

import numpy as np

from safety_filter import CAM_HEIGHT, POLE_RADIUS, PoleTracker


DEFAULT_MATCH_RADIUS_M = 0.10


class VisibleMissPoleTracker(PoleTracker):
    """Expire a track after consecutive unsupported checks in a conservative viewing sector."""

    # Stay clear of the edge of the detector's field of view and the close-range crop.
    MIN_VISIBLE_M = 0.28
    MAX_VISIBLE_M = 1.25
    VISIBLE_HALF_ANGLE = np.deg2rad(45)

    def __init__(self, miss_limit, match_radius=DEFAULT_MATCH_RADIUS_M):
        self.miss_limit = miss_limit
        self.match_radius = match_radius
        super().__init__()

    def reset(self):
        super().reset()
        self.expired_positions = []
        self.frame_usable_for_expiry = True

    def update(self, mask, x, y, yaw=0.0, z=CAM_HEIGHT):
        prior_hits = {id(track): track["hits"] for track in self.tracks}
        sightings = super().update(mask, x, y, yaw, z)
        usable = self.frame_usable_for_expiry and np.count_nonzero(mask) / mask.size <= self.glitch_fraction
        self._expire_visible_misses(prior_hits, sightings, np.array([x, y]), yaw, usable)
        return sightings

    def _expire_visible_misses(self, prior_hits, sightings, origin, yaw, usable):
        offsets = np.asarray(sightings).reshape(-1, 2) - origin
        kept = []
        for track in self.tracks:
            position = track["p"] - origin
            supported = (track["hits"] > prior_hits.get(id(track), 0)
                         or np.any(np.linalg.norm(offsets - position, axis=1) <= self.match_radius))
            if usable and not supported and self._visible(position, track["P"], offsets, yaw):
                misses = track.get("visible_misses", 0) + 1
                if misses >= self.miss_limit:
                    self.expired_positions.append(track["p"].tolist())
                    continue
                track["visible_misses"] = misses
            else:
                track["visible_misses"] = 0
            kept.append(track)
        self.tracks = kept

    def _visible(self, position, covariance, sightings, yaw):
        distance = np.linalg.norm(position)
        if not self.MIN_VISIBLE_M < distance < self.MAX_VISIBLE_M:
            return False
        radial = position / distance
        lateral = np.array([-radial[1], radial[0]])
        range_error = np.sqrt(max(0.0, radial @ covariance @ radial))
        cross_error = np.sqrt(max(0.0, lateral @ covariance @ lateral))
        closest = distance - range_error
        if closest < self.MIN_VISIBLE_M or distance + range_error > self.MAX_VISIBLE_M:
            return False
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        bearing = np.arccos(np.clip(heading @ radial, -1.0, 1.0))
        angular_buffer = np.arctan2(POLE_RADIUS + cross_error, closest)
        if bearing + angular_buffer > self.VISIBLE_HALF_ANGLE:
            return False
        along = sightings @ radial
        across = np.abs(sightings @ lateral)
        occluded = np.any((along > 0) & (along + POLE_RADIUS < closest)
                          & (across <= 2 * POLE_RADIUS + cross_error))
        return not occluded
