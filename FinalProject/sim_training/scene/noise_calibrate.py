"""Calibrate mask_noise so that degraded geometry masks differ from the truth as much as the real
masker's masks do, on the same real frames (truth = the offline pole map projected per frame).

Precision is reported but not fitted: the map holds only poles seen within 2.2 m, so far real poles
count as "false positives" against it. Recall, width (coverage ratio and its spread) and base error
are fitted. The prepared frames are cached in data/noise_cache/, so refits take a minute or two.

    python -m sim_training.scene.noise_calibrate --masker v2 --trials 40 45 50 ...
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import itertools
import json
import multiprocessing as mp
import pickle
from pathlib import Path

import cv2
import numpy as np

from pole_features import BINS, mask_features
from sim_training.scene import mask_noise

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "data" / "noise_cache"
STEP, BB, RAD = 2, 0.11, 0.053
WEIGHTS = dict(strip_agree=2, recall=3, coverage_ratio=3, coverage_ratio_iqr=1, base_err=2, base_abs_err=2)


def stats(fr, ft):
    fr, ft = np.array(fr), np.array(ft)
    occ_r, occ_t = fr[:, :BINS] > 0, ft[:, :BINS] > 0
    both = occ_r & occ_t
    ratio = fr[:, :BINS][both] / np.maximum(ft[:, :BINS][both], 1e-6)
    berr = fr[:, BINS:][both] - ft[:, BINS:][both]
    return dict(strip_agree=float((occ_r == occ_t).mean()), recall=float(both.sum() / max(occ_t.sum(), 1)),
                precision=float(both.sum() / max(occ_r.sum(), 1)), coverage_ratio=float(np.median(ratio)),
                coverage_ratio_iqr=float(np.percentile(ratio, 75) - np.percentile(ratio, 25)),
                base_err=float(np.median(berr)), base_abs_err=float(np.median(np.abs(berr))))


def compact(m):
    r, c = np.nonzero(m)
    r0, c0 = r.min(), c.min()
    return (int(r0), int(c0), m[r0:r.max() + 1, c0:c.max() + 1].copy())


def expand(parts, shape):
    out = []
    for r0, c0, sub in parts:
        m = np.zeros(shape, bool)
        m[r0:r0 + sub.shape[0], c0:c0 + sub.shape[1]] = sub
        out.append(m)
    return out


def prepare(masker, trials):
    from augmentation.augment import pole_mask_hsv
    from sim_training.scene import map_solve as ms
    from sim_training.scene.feature_gap import trial_name
    from sim_training.scene.map_check import guard_zone
    from sim_training.scene.masker import pole_mask_v2
    from sim_training.scene.pole_camera import PoleCamera
    if masker == "v2":
        best = json.loads((HERE.parent / "reports" / "masker_tune.json").read_text())["best"]
        kw = {k: best[k] for k in ("s_drop", "v_drop", "hue_widen", "grow_iters")}
        fn = lambda im, c: pole_mask_v2(im, c, **kw)
    else:
        kw, fn = {}, pole_mask_hsv
    cam = PoleCamera(step=STEP)
    cam.scene["blue_bottom_m"], cam.scene["pole_radius_m"] = BB, RAD
    zone = guard_zone(cam)
    cam.guard = zone
    items, f_real, f_true = [], [], []
    for t in trials:
        name = trial_name(t)
        d = ms.ROOT / "il_dataset" / name
        color = (d / "masks" / "pole_color.txt").read_text().strip()
        frames, meta = ms.load_flight(d)
        poles, _, _ = ms.solve_scaled(frames, blue_bottom=BB, radius=RAD)
        P = [tuple(q["p"]) for q in poles]
        for f in frames[::2]:
            if (f["mask"] > 0).mean() > 0.35:
                continue
            st = f["state"]
            pms = cam.pole_masks((f["x"], f["y"], f["z"]), P, st.get("yaw", 0.0), -st.get("pitch", 0.0), -st.get("roll", 0.0))
            true = np.zeros(cam.shape, bool)
            for m in pms:
                true |= m
            img = cv2.imread(str(d / f["image"]))[ms.CROP - meta["crop_top"]:]
            real = (fn(img, color) > 0)[::STEP, ::STEP][:cam.shape[0]] & ~zone
            items.append([compact(m) for m in pms])
            f_real.append(mask_features(real.astype(np.uint8)))
            f_true.append(mask_features(true.astype(np.uint8)))
        print(f"prepared {name}: {len(poles)} poles", flush=True)
    return dict(masker=masker, masker_params=kw, shape=cam.shape, zone=zone, items=items,
                f_real=np.array(f_real), f_true=np.array(f_true), trials=list(trials))


_C = None


def _init(path):
    global _C
    _C = pickle.loads(Path(path).read_bytes())


def score(prm):
    shape, zone = _C["shape"], _C["zone"]
    rng = np.random.default_rng(0)
    fs = []
    for parts in _C["items"]:
        pms = expand(parts, shape)
        m = mask_noise.degrade(pms if pms else [np.zeros(shape, bool)], rng, STEP, prm if pms else dict(prm, miss_p=1.0))
        if m is None:
            m = np.zeros(shape, bool)
        fs.append(mask_features((m & ~zone).astype(np.uint8)))
    return prm, stats(fs, _C["f_true"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--masker", choices=("v1", "v2"), default="v2")
    p.add_argument("--trials", type=int, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"{args.masker}_{'-'.join(map(str, args.trials))}.pkl"
    if not cache.exists():
        cache.write_bytes(pickle.dumps(prepare(args.masker, args.trials)))
    c = pickle.loads(cache.read_bytes())
    target = stats(c["f_real"], c["f_true"])
    print(f"{len(c['items'])} frames. TARGET (real masker vs map)", json.dumps({k: round(v, 3) for k, v in target.items()}), flush=True)
    grid = []
    for edge, miss, (gp, gf), base, false in itertools.product(
            (0.0, 2.0, 4.0, 6.0), (0.05, 0.1, 0.15, 0.2), ((0.3, 0.3), (0.6, 0.5)),
            ((0.0, 0.0), (-2.0, 6.0), (0.0, 10.0)), (0.03, 0.08)):
        grid.append(dict(mask_noise.DEFAULT, edge_px=(0.0, edge), miss_p=miss, glare_p=gp, glare_frac=(0.0, gf),
                         base_raise_px=base, false_p=false, false_w_px=(8.0, 24.0)))
    rows = []
    with mp.Pool(args.workers, initializer=_init, initargs=(str(cache),)) as pool:
        for prm, s in pool.imap_unordered(score, grid):
            rows.append(dict(params=prm, stats=s, loss=sum(w * abs(s[k] - target[k]) for k, w in WEIGHTS.items())))
    rows.sort(key=lambda r: r["loss"])
    for r in rows[:5]:
        print(round(r["loss"], 4), json.dumps({k: round(v, 3) for k, v in r["stats"].items()}), json.dumps(r["params"]))
    best = rows[0]
    out = HERE / f"noise_{args.masker}.json"
    out.write_text(json.dumps(dict(masker=args.masker, masker_params=c["masker_params"], target=target,
                                   params=best["params"], stats=best["stats"], fitted=list(WEIGHTS),
                                   note="precision not fitted: the map lacks real poles beyond 2.2 m"),
                              indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
