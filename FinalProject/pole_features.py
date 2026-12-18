"""
pole_features.py - turn a pole mask into a small "what is ahead" vector.

The image is split into BINS vertical strips, left to right. Each strip gets two numbers:
    coverage  - fraction of the strip's pixels that are pole (tall / near poles cover more)
    base      - how far down the image the lowest pole pixel reaches, 0 (top) .. 1 (bottom).
                Poles stand on the floor, so a lower base means a closer pole.
Strips with too little pole (speckle from analog glitches, floor bands) count as empty.
This handles any number of poles, including ones that overlap and merge in the mask.

Mirroring the image left-right is reversing the strips (see `mirror`), which is how training
augments with flips (vy is negated at the same time).

Usage (precompute features for every trial):
    python pole_features.py cache il_dataset
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

DEMO_RATE_HZ = 17.7      # median frame rate of the recorded demos (0.057 s per frame, trials 92-104)
BINS = 16
MIN_COVERAGE = 0.06          # strip must be at least this much pole to count (speckle is lower)
FEATURES = 2 * BINS


def mask_features(mask, bins=BINS, min_coverage=MIN_COVERAGE):
    """mask: HxW uint8 (pole > 0). Returns float32 [2*bins]: coverage[bins] then base[bins]."""
    m = mask > 0
    h, w = m.shape
    cov_col = m.mean(axis=0)                                   # [W]
    rows = np.arange(h, dtype=np.float32)[:, None]
    low_col = np.where(m, rows, -1).max(axis=0)                # lowest pole row per column, -1 if none
    edges = np.linspace(0, w, bins + 1).astype(int)
    cov = np.zeros(bins, np.float32)
    base = np.zeros(bins, np.float32)
    for b in range(bins):
        c = cov_col[edges[b]:edges[b + 1]]
        cov[b] = c.mean()
        ok = c >= min_coverage
        if cov[b] >= min_coverage and ok.any():
            base[b] = (low_col[edges[b]:edges[b + 1]][ok].max() + 1) / h
        else:
            cov[b] = 0.0
    return np.concatenate([cov, base]).astype(np.float32)


def mirror(features):
    """Features of the left-right mirrored image. Works on [..., 2*bins]."""
    f = np.asarray(features)
    bins = f.shape[-1] // 2
    return np.concatenate([f[..., :bins][..., ::-1], f[..., bins:][..., ::-1]], axis=-1)


def frame_features(frame_bgr, color):
    """Live path: BGR frame -> features, using the same HSV mask as the training data."""
    from augmentation.augment import pole_mask_hsv
    return mask_features(pole_mask_hsv(frame_bgr, color))


def trial_path(data_dir, number):
    """Folder of a trial number: trial_07, trial_104, or labelled like trial_255_shared."""
    plain = Path(data_dir) / f"trial_{number:02d}"
    if plain.is_dir():
        return plain
    return next(iter(sorted(Path(data_dir).glob(f"trial_{number:02d}_*"))), plain)


def cache_trial(trial_dir):
    """Write pole_features.npy [frames, FEATURES] in data_log order."""
    trial_dir = Path(trial_dir)
    log = json.loads((trial_dir / "data_log.json").read_text())
    out = np.zeros((len(log), FEATURES), np.float32)
    for i, entry in enumerate(log):
        stem = Path(entry["image_path"]).stem
        mask = cv2.imread(str(trial_dir / "masks" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            out[i] = mask_features(mask)
    np.save(trial_dir / "pole_features.npy", out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache", help="precompute pole_features.npy for every trial in a dataset folder")
    c.add_argument("data_dir")
    args = parser.parse_args()
    trials = sorted(p for p in Path(args.data_dir).iterdir() if p.is_dir() and p.name.startswith("trial_"))
    for t in trials:
        f = cache_trial(t)
        print(f"{t.name}: {len(f)} frames, {np.mean(f[:, :BINS].sum(1) > 0):.0%} with a pole")


if __name__ == "__main__":
    main()
