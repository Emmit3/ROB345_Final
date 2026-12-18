"""Pole masks for courses that mix blue and red/pink poles (trials *_shared).

One wide blue-to-red colour range is used, then only tall shapes that start at the top of the image are kept.
Poles run out of the top of the cropped frame; the dark blue wall base, chairs and cables do not.

    python mixed_masks.py il_dataset/trial_*_shared      # writes masks/ and pole_features.npy
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from pole_features import cache_trial

MIN_RUN = 33        # px: shortest vertical run that counts as a pole (the wall base is at most about 30)
MAX_TOP = 25        # px from the top of the cropped image where a pole must already be visible
TALL = 150          # px: a blob this tall may start lower, down to GLARE_TOP (chairs are under 80)
GLARE_TOP = 110     # px: still above the floor, net and cables
MAX_WIDTH = 220     # px: wider blobs are tinted walls from analog colour glitches, not poles


def pole_coloured(frame_bgr):
    """Cyan-blue through purple, pink and red, including pale and dark shades. Excludes turf and white wall."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (88, 38, 45), (179, 255, 255)) | cv2.inRange(hsv, (0, 35, 45), (20, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def mixed_mask(frame_bgr):
    tall = cv2.morphologyEx(pole_coloured(frame_bgr), cv2.MORPH_OPEN, np.ones((MIN_RUN, 1), np.uint8))
    tall = cv2.morphologyEx(tall, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))
    # join the pieces above and below a prop guard, following a leaning pole; pad so the border is not eroded
    pad = cv2.copyMakeBorder(tall, 50, 50, 10, 10, cv2.BORDER_CONSTANT)
    joined = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, np.ones((45, 9), np.uint8))[50:-50, 10:-10]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined)
    keep = np.zeros_like(tall)
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        reaches_top = y <= MAX_TOP or (h >= TALL and y <= GLARE_TOP)      # glare can wash out the top of a close pole
        if reaches_top and w <= MAX_WIDTH and h >= 45 and area >= 200:
            keep[(lab == k) & (tall > 0)] = 255
    return keep


def main(folders):
    for folder in map(Path, folders):
        out = folder / "masks"
        out.mkdir(exist_ok=True)
        for p in sorted((folder / "images").glob("*.jpg")):
            cv2.imwrite(str(out / f"{p.stem}.png"), mixed_mask(cv2.imread(str(p))))
        (out / "pole_color.txt").write_text("mixed")
        f = cache_trial(folder)
        print(f"{folder.name}: {len(f)} frames, {np.mean(f[:, :16].sum(1) > 0):.0%} with a pole")


if __name__ == "__main__":
    main(sys.argv[1:])
