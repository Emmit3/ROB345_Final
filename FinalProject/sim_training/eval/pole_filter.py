"""Opt-in pole observations and world-frame tracks for the existing CBF."""

from collections import deque
import time

import numpy as np

from safety_filter import CAM_HEIGHT
from sim_training.eval.track_expiry import VisibleMissPoleTracker
from sim_training.scene.close_range_map import fit_stationary_pole, observe_cylinder
from sim_training.scene.fisheye import rot_z
from sim_training.scene.map_solve import sightings


class PoseSamples:
    """Share the last complete radio sample with the prediction thread."""

    def __init__(self):
        self.latest = None

    def observe(self, host_time, radio_ms, xyz, velocity_world, yaw_deg):
        z = xyz[2]
        self.latest = (host_time, np.radians(yaw_deg), z) if np.isfinite([z, yaw_deg]).all() else None

    def read(self):
        sample = self.latest
        if sample is not None and 0 <= time.perf_counter() - sample[0] <= .20 and sample[2] > .10:
            return sample[1:]
        return None


class CalibratedPoleTracker(VisibleMissPoleTracker):
    """Separate color masks, one match per track per frame, and guarded multi-view updates."""

    def __init__(self, miss_limit, match_radius, pose=None):
        self.pose = pose
        super().__init__(miss_limit, match_radius)

    def reset(self):
        super().reset()
        self.yaw = 0.0
        self.steps = 0
        self.pose_fresh = False
        self.map_fits = 0

    def _detections(self, masks, position, yaw, z):
        rotation = rot_z(yaw)
        detections = []
        usable = True
        for color, mask in masks.items():
            for shape in sightings(mask):
                obs = observe_cylinder(shape, [*position, z], rotation)
                if obs is None:
                    usable = False
                    continue
                r, b = obs["r"], obs["bearing"]
                floor, width = obs["rf"], obs["rw"]
                disagreement = abs(floor - width) if np.isfinite([floor, width]).all() else 0.0
                conflicting = disagreement > .10 + .20 * min(floor, width)
                if conflicting and floor < r:
                    r, b = floor, obs["floor_bearing"]
                camera = obs["cam"]
                point, cov = self.measurement(r, b, *camera, yaw=0.0)
                offset = point - position
                distance = np.linalg.norm(offset)
                bearing = (np.arctan2(offset[1], offset[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
                if distance > self.max_range or (abs(bearing) > self.max_bearing and distance > self.near_any_angle):
                    continue
                # Do not triangulate from a disputed range or a visibly incomplete silhouette.
                reliable = not conflicting and np.isfinite(width) and not shape["edge"]
                cov += np.eye(2) * (.025 ** 2 + min(.10, disagreement / 2) ** 2)
                detections.append(dict(p=point, P=cov, color=color, observation=obs if reliable else None))
        return detections, usable

    def _pairs(self, detections):
        pairs = []
        for i, track in enumerate(self.tracks):
            for j, detection in enumerate(detections):
                if track["color"] != detection["color"]:
                    continue
                delta = detection["p"] - track["p"]
                covariance = track["P"] + detection["P"]
                score = delta @ np.linalg.solve(covariance, delta)
                if score < self.gate_chi2:
                    pairs.append((score, i, j))
        return sorted(pairs)

    def _correct_track(self, track, detection, unambiguous):
        P = track["P"]
        K = np.linalg.solve(P + detection["P"], P).T
        track["p"] += K @ (detection["p"] - track["p"])
        residual = (np.eye(2) - K) @ P
        track["P"] = (residual + residual.T) / 2
        track["hits"] += 1

        history = track["views"]
        if self.steps - track["last_seen"] > 6:
            history.clear()
        track["last_seen"] = self.steps
        if not unambiguous or detection["observation"] is None:
            return
        history.append(detection["observation"])
        fit = fit_stationary_pole(history, minimum_baseline=.10)
        if fit is None or fit["bearing_rms_deg"] > 3.0:
            return
        delta = fit["p"] - track["p"]
        if np.linalg.norm(delta) <= .15 and np.linalg.norm(fit["p"] - detection["p"]) <= .20:
            track["p"] += .35 * delta
            track["P"] += np.outer(delta, delta) * .12
            self.map_fits += 1

    def update(self, masks, x, y, yaw=0.0, z=CAM_HEIGHT):
        self.steps += 1
        self.map_fits = 0
        for track in self.tracks:
            track["P"] += self.ODOM_SIGMA_PER_STEP ** 2 * np.eye(2)
        pose = (yaw, z) if self.pose is None else self.pose()
        self.pose_fresh = pose is not None
        combined = np.bitwise_or.reduce(tuple(masks.values()))
        if (pose is None or not self.frame_usable_for_expiry
                or np.count_nonzero(combined) / combined.size > self.glitch_fraction):
            for track in self.tracks:
                track["visible_misses"] = 0
            if pose is not None:
                self.yaw = pose[0]
            return []
        self.yaw, z = pose

        position = np.array([x, y])
        detections, usable = self._detections(masks, position, self.yaw, z)
        prior_hits = {id(track): track["hits"] for track in self.tracks}
        pairs = self._pairs(detections)
        matched_tracks, matched_detections = set(), set()
        for score, i, j in pairs:
            if i in matched_tracks or j in matched_detections:
                continue
            certain = not any((other_i == i or other_j == j) and (other_i, other_j) != (i, j)
                              and other_score < score + 2.0 for other_score, other_i, other_j in pairs)
            self._correct_track(self.tracks[i], detections[j], certain)
            matched_tracks.add(i)
            matched_detections.add(j)
        for j, detection in enumerate(detections):
            if j in matched_detections:
                continue
            if any(track["color"] == detection["color"] and
                   np.linalg.norm(track["p"] - detection["p"]) <= self.match_radius for track in self.tracks):
                continue
            self.tracks.append(dict(p=detection["p"].copy(), P=detection["P"].copy(),
                                    color=detection["color"], hits=1, views=deque(maxlen=24),
                                    last_seen=self.steps))
        self.tracks = [t for t in self.tracks if t["p"][0] > x - self.forget_behind]
        seen = [d["p"] for d in detections]
        self._expire_visible_misses(prior_hits, seen, position, self.yaw, usable)
        return seen


def configure_pole_filter(policy, tracker):
    """Switch just the pole-map branch. Keep the learned mask inputs and the body-frame CBF grid."""
    policy.map = tracker
    make_mask = policy.mask_fn
    filter_velocity = policy.cbf.filter

    def colored_masks(crop, color):
        colors = ("red", "blue") if color == "mixed" else (color,)
        return {c: make_mask(crop, c) for c in colors}

    def filter_in_body(u_ref, pos, poles, vel=(0.0, 0.0), margins=None):
        body_to_world = rot_z(tracker.yaw)[:2, :2]
        relative_poles = np.asarray(poles).reshape(-1, 2) - pos
        return filter_velocity(u_ref, (0.0, 0.0), relative_poles @ body_to_world,
                               np.asarray(vel) @ body_to_world, margins)

    policy.mask_fn = colored_masks
    policy.cbf.filter = filter_in_body
