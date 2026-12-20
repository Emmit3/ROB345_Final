"""Make geometry pole masks fail the way real masks do (calibrated in scene/noise_calibrate.py).

Per pole:  edge loss   - the shaded sides of the cylinder are not pole-coloured: erode each side by a
                         random number of full-resolution pixels;
           glare       - near poles (reaching the top of the image) lose a random top fraction;
           miss        - the whole pole is lost (dark / out-of-colour);
           base        - the bottom edge moves: raised (black base / shadow read as not-pole) or lowered;
Per frame: false blob  - a tall thin pole-coloured blob with no pole behind it (netting, chairs);
           gap         - a random horizontal band of the mask is lost (guard shadow, analog line).
"""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = dict(edge_px=(0.0, 4.0), glare_p=0.5, glare_frac=(0.0, 0.5), miss_p=0.03,
               false_p=0.05, gap_p=0.05, base_raise_px=(0.0, 0.0), false_w_px=(3.0, 10.0))


def load(path=HERE / "noise.json"):
    p = Path(path)
    return {**DEFAULT, **json.loads(p.read_text(encoding="utf-8"))["params"]} if p.exists() else dict(DEFAULT)


def degrade(pole_masks, rng, step, p):
    """pole_masks: list of boolean masks on the camera grid (every `step` full-res pixels)."""
    h, w = (pole_masks[0].shape if pole_masks else (0, 0))
    out = None
    for m in pole_masks:
        if rng.random() < p["miss_p"]:
            continue
        e = rng.uniform(*p["edge_px"]) / step
        k = int(np.floor(e)) + (1 if rng.random() < e - np.floor(e) else 0)
        if k > 0:
            m = cv2.erode(m.astype(np.uint8), np.ones((1, 2 * k + 1), np.uint8)) > 0
        if m[0].any() and rng.random() < p["glare_p"]:
            rows = np.nonzero(m.any(1))[0]
            cut = int(rng.uniform(*p["glare_frac"]) * (rows.max() - rows.min() + 1))
            m = m.copy()
            m[:rows.min() + cut] = False
        lo, hi = p.get("base_raise_px", (0.0, 0.0))
        if hi > lo or lo != 0:
            k = int(round(rng.uniform(lo, hi) / step))
            rows = np.nonzero(m.any(1))[0]
            if k and len(rows) > abs(k) + 1:
                m = m.copy()
                b = rows.max()
                if k > 0:                                # raise: drop the bottom k rows
                    m[b - k + 1:b + 1] = False
                else:                                    # lower: extend the bottom row down
                    m[b + 1:b + 1 - k] = m[b]
        out = m if out is None else (out | m)
    if out is None:
        if not pole_masks:
            return None
        out = np.zeros_like(pole_masks[0])
    if rng.random() < p["false_p"]:
        out = out.copy()
        bw = max(1, int(rng.uniform(*p.get("false_w_px", (3.0, 10.0))) / step))
        bh = int(rng.uniform(0.2, 0.6) * h)
        x0 = rng.integers(0, w - bw)
        y1 = rng.integers(bh, h)
        out[y1 - bh:y1, x0:x0 + bw] = True
    if rng.random() < p["gap_p"]:
        out = out.copy()
        y0 = rng.integers(0, h)
        out[y0:y0 + max(1, int(rng.uniform(4, 16) / step))] = False
    return out
