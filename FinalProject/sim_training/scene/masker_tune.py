"""Score maskers against the offline pole map projected into each frame (own-room flights only: the
shared trials use another drone's camera, which our lens calibration does not describe).

    python -m sim_training.scene.masker_tune --trials 40 45 50 55 62 66 71 77 85 93 100 103
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from pole_features import BINS, mask_features
from sim_training.scene import map_solve as ms
from sim_training.scene.feature_gap import trial_name
from sim_training.scene.map_check import guard_zone, projected
from sim_training.scene.masker import pole_mask_v2
from augmentation.augment import pole_mask_hsv

REPORTS = Path(__file__).resolve().parents[1] / "reports"
STEP = 2
BB, RAD = 0.11, 0.053


def prepare(names, cam, zone, every=2):
    """Per flight: frames (scale-corrected), map, the truth features and the raw images."""
    out = []
    for name in names:
        d = ms.ROOT / "il_dataset" / name
        color = (d / "masks" / "pole_color.txt").read_text().strip()
        frames, meta = ms.load_flight(d)
        poles, _, k = ms.solve_scaled(frames, blue_bottom=BB, radius=RAD)
        items = []
        for f in frames[::every]:
            if (f["mask"] > 0).mean() > 0.35:
                continue
            img = cv2.imread(str(d / f["image"]))[ms.CROP - meta["crop_top"]:]
            true = projected(cam, f, poles) & ~zone
            items.append(dict(img=img, truth=mask_features(true.astype(np.uint8))))
        out.append(dict(name=name, color=color, items=items))
        print(f"prepared {name} ({color}, {len(poles)} poles, scale {k:.2f}, {len(items)} frames)", flush=True)
    return out


def score(flights, masker, zone, cam_shape):
    fr, ft = [], []
    for fl in flights:
        for it in fl["items"]:
            m = masker(it["img"], fl["color"]) > 0
            m = m[::STEP, ::STEP][:cam_shape[0]] & ~zone
            fr.append(mask_features(m.astype(np.uint8)))
            ft.append(it["truth"])
    fr, ft = np.array(fr), np.array(ft)
    occ_r, occ_t = fr[:, :BINS] > 0, ft[:, :BINS] > 0
    both = occ_r & occ_t
    ratio = fr[:, :BINS][both] / np.maximum(ft[:, :BINS][both], 1e-6)
    berr = fr[:, BINS:][both] - ft[:, BINS:][both]
    return dict(strip_agree=float((occ_r == occ_t).mean()), recall=float(both.sum() / max(occ_t.sum(), 1)),
                precision=float(both.sum() / max(occ_r.sum(), 1)), coverage_ratio=float(np.median(ratio)),
                coverage_abs_err=float(np.abs(fr[:, :BINS] - ft[:, :BINS]).mean()),
                base_err=float(np.median(berr)), base_abs_err=float(np.median(np.abs(berr))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, nargs="+", required=True)
    args = p.parse_args()
    from sim_training.scene.pole_camera import PoleCamera
    cam = PoleCamera(step=STEP)
    cam.scene["blue_bottom_m"], cam.scene["pole_radius_m"] = BB, RAD
    zone = guard_zone(cam)
    flights = prepare([trial_name(t) for t in args.trials if trial_name(t)], cam, zone)
    rows = [dict(masker="v1 (live today)", **score(flights, pole_mask_hsv, zone, cam.shape))]
    print(json.dumps(rows[-1]), flush=True)
    for s_drop, v_drop, hw, gi in itertools.product((20, 35, 50), (20, 40), (0, 6), (0, 1)):
        kw = dict(s_drop=s_drop, v_drop=v_drop, hue_widen=hw, grow_iters=gi)
        rows.append(dict(masker="v2", **kw, **score(flights, lambda im, c: pole_mask_v2(im, c, **kw), zone, cam.shape)))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
    best = max(rows[1:], key=lambda r: r["strip_agree"] - r["coverage_abs_err"])
    print("BEST", json.dumps(best))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "masker_tune.json").write_text(json.dumps(dict(rows=rows, best=best), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
