"""Remembered poles as model input: the nearest NEAREST poles, including ones that have left the view.

Runs the same Kalman pole tracker as the CBF filter (safety_filter.PoleTracker) over a recorded flight,
frame by frame and forward only, so training sees what the drone would have known at that moment.

    python pole_map.py il_dataset        # writes pole_map.npy [frames, NEAREST * 3] into every trial folder
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from safety_filter import PoleTracker

NEAREST = 3
SLOT = 3                    # per pole: forward (m), left (m), 1 = filled
MAP_FEATURES = NEAREST * SLOT


def map_features(tracker, x, y):
    """Nearest remembered poles relative to the drone, nearest first; unused slots are zero."""
    rel = [t["p"] - np.array([x, y]) for t in tracker.confirmed()]
    out = np.zeros((NEAREST, SLOT), np.float32)
    for i, r in enumerate(sorted(rel, key=lambda r: float(r @ r))[:NEAREST]):
        out[i] = r[0], r[1], 1
    return out.ravel()


def track_positions(log):
    """(forward, left) metres from the start of a recorded flight. Trial 264 took off with its heading at about
    115 degrees, so its logged x/y are turned; turn them back into the drone's own axes."""
    s0 = log[0]["state"]
    dx = np.array([e["state"]["x"] - s0["x"] for e in log], np.float32)
    dy = np.array([e["state"]["y"] - s0["y"] for e in log], np.float32)
    yaw = np.radians(s0.get("yaw", 0.0))
    if abs(yaw) < np.radians(45):       # normal flights: yaw is only a few degrees of noise
        return dx, dy
    c, s = np.cos(yaw), np.sin(yaw)
    return np.float32(c * dx + s * dy), np.float32(c * dy - s * dx)


def cache_map(trial_dir):
    trial_dir = Path(trial_dir)
    log = json.loads((trial_dir / "data_log.json").read_text())
    xs, ys = track_positions(log)
    tracker, out = PoleTracker(), np.zeros((len(log), MAP_FEATURES), np.float32)
    for i, e in enumerate(log):
        mask = cv2.imread(str(trial_dir / "masks" / f"{Path(e['image_path']).stem}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            tracker.update(mask, float(xs[i]), float(ys[i]))
        out[i] = map_features(tracker, xs[i], ys[i])
    np.save(trial_dir / "pole_map.npy", out)
    return out


if __name__ == "__main__":
    for d in sorted(Path(sys.argv[1]).glob("trial_*")):
        if (d / "pole_features.npy").exists():
            m = cache_map(d).reshape(-1, NEAREST, SLOT)
            behind = (m[:, :, 2] > 0) & (np.abs(np.arctan2(m[:, :, 1], m[:, :, 0])) > np.radians(60))
            print(f"{d.name}: {len(m)} frames, {m[:, 0, 2].mean():.0%} with a remembered pole, "
                  f"{behind.any(1).mean():.0%} with one beside or behind")
