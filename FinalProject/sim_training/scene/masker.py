"""Pole masker v2: the live colour threshold, plus faint pole-coloured pixels that touch it.

Real masks lose the shaded edges of each cylinder and the glare-washed tops of near poles: those
pixels have the pole's hue but less saturation / brightness than the threshold. v2 keeps today's
mask (augmentation.augment.pole_mask_hsv) as confident seeds and grows each seed into a weaker
threshold (hysteresis), so faint pixels are only accepted when they are connected to a real pole.
Tuned against the offline pole map projected into the frames (scene/masker_tune.py).
"""
import cv2
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from augmentation.augment import POLE_COLORS, pole_mask_hsv  # noqa: E402

DEFAULT = dict(s_drop=35, v_drop=30, hue_widen=6, grow_iters=0)


def weak_ranges(color, s_drop, v_drop, hue_widen):
    out = []
    for lo, hi in POLE_COLORS[color]:
        h0, h1 = lo[0], hi[0]
        h0 = max(0, h0 - hue_widen) if h0 > 0 else 0
        h1 = min(179, h1 + hue_widen) if h1 < 179 else 179
        out.append(((h0, max(0, lo[1] - s_drop), max(0, lo[2] - v_drop)), (h1, hi[1], hi[2])))
    return out


def pole_mask_v2(frame_bgr, color="blue", s_drop=DEFAULT["s_drop"], v_drop=DEFAULT["v_drop"],
                 hue_widen=DEFAULT["hue_widen"], grow_iters=DEFAULT["grow_iters"]):
    strong = pole_mask_hsv(frame_bgr, color) > 0
    if not strong.any():
        return strong.astype(np.uint8) * 255
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    weak = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in weak_ranges(color, s_drop, v_drop, hue_widen):
        weak |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    weak = (weak > 0) | strong
    weak = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    out = keep[lab]
    for _ in range(grow_iters):          # optional extra growth by one pixel into weak pixels
        out = out | (cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (weak > 0)
    return out.astype(np.uint8) * 255
