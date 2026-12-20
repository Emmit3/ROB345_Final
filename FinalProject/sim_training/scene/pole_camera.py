"""Pole masks straight from geometry: rays through the fisheye fitted to the real camera
(sim_calibration/calibration.json), tilted by the drone's attitude, intersected with the poles' blue
part, with the real prop-guard pixels removed. Same 640x480 frame with the top crop as the real
pipeline, sampled every STEP pixels; pole_features.mask_features turns it into features unchanged.

A rendered sim frame is drawn from the same geometry, so thresholding it would give the same mask;
this skips the 139 ms render (about 2 ms per frame at STEP 4).
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from pole_features import mask_features  # noqa: E402
from sim_training.scene.fisheye import camera_rays, rot_x, rot_y, rot_z  # noqa: E402  (same code as sim_calibration)

FRAME_W, FRAME_H = 640, 480
CROP_TOP = 110          # rows the real pipeline drops (sky / ceiling)


class PoleCamera:
    def __init__(self, step=4, calibration=ROOT / "sim_calibration", scene=HERE / "scene.json"):
        self.scene = json.loads(Path(scene).read_text(encoding="utf-8"))
        cal = json.loads((Path(calibration) / "calibration.json").read_text(encoding="utf-8"))
        cam = cal["camera"]
        self.step = step
        v, u = np.mgrid[CROP_TOP:FRAME_H:step, 0:FRAME_W:step].astype(np.float64)
        rays = camera_rays(u + step / 2, v + step / 2, cam["f"], cam["k1"], cam["cy"])   # block centres
        self.rays = rays @ rot_y(np.radians(cam["mount_tilt_deg"])).T      # body frame: x fwd, y left, z up
        self.shape = self.rays.shape[:2]
        # prop guards hide whatever is behind them; one real template per episode
        self.guards = []
        for p in cal["guards"]["templates"]:
            g = cv2.imread(str(Path(calibration) / p), cv2.IMREAD_UNCHANGED)
            if g is not None:
                a = g[CROP_TOP:, :, 3] > 128
                r = np.minimum(np.arange(0, a.shape[0], step) + step // 2, a.shape[0] - 1)
                c = np.minimum(np.arange(0, a.shape[1], step) + step // 2, a.shape[1] - 1)
                self.guards.append(a[np.ix_(r, c)])
        self.guard = np.zeros(self.shape, bool)

    def new_episode(self, rng):
        self.guard = self.guards[rng.integers(len(self.guards))] if self.guards else np.zeros(self.shape, bool)

    def mask(self, pos_xyz, poles, yaw_deg=0.0, nose_down_deg=0.0, left_down_deg=0.0):
        """Boolean mask (rows, cols) of pole pixels seen from the drone at pos_xyz."""
        out = np.zeros(self.shape, bool)
        for m in self.pole_masks(pos_xyz, poles, yaw_deg, nose_down_deg, left_down_deg):
            out |= m
        return out

    def pole_masks(self, pos_xyz, poles, yaw_deg=0.0, nose_down_deg=0.0, left_down_deg=0.0):
        """One boolean mask per visible pole (guards removed), for per-pole mask degradation."""
        R = rot_z(np.radians(yaw_deg)) @ rot_y(np.radians(nose_down_deg)) @ rot_x(-np.radians(left_down_deg))
        d = self.rays @ R.T
        cam = np.asarray(pos_xyz, float) + R @ np.asarray(self.scene["camera_offset_m"])
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        a = dx * dx + dy * dy + 1e-12
        r2 = self.scene["pole_radius_m"] ** 2
        lo, hi = self.scene["blue_bottom_m"], self.scene["blue_top_m"]
        out = []
        for px, py in poles:
            ox, oy = cam[0] - px, cam[1] - py
            b = ox * dx + oy * dy
            disc = b * b - a * (ox * ox + oy * oy - r2)
            ok = disc > 0
            if not ok.any():
                continue
            t = (-b - np.sqrt(np.where(ok, disc, 0))) / a
            z = cam[2] + t * dz
            m = ok & (t > 0) & (z > lo) & (z < hi) & ~self.guard
            if m.any():
                out.append(m)
        return out

    def features(self, mask):
        return mask_features(mask.astype(np.uint8))
