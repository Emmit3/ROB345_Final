"""Recompute real pole features into a NEW folder; il_dataset is never written.

Every own-drone image is cropped to the live crop (top 110 rows of the 480-row frame removed; trials
39-68 were stored at crop 80, so 30 extra rows are dropped) and masked with the chosen masker.
Shared trials (another drone, mixed-colour masks) keep their existing features.

    python -m sim_training.scene.refeature --masker v2 --out real_v2
    python -m sim_training.scene.refeature --masker v1 --out real_v1c
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import multiprocessing as mp
import shutil
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIVE_CROP = 110


def masker_fn(name):
    if name == "v1":
        from augmentation.augment import pole_mask_hsv
        return pole_mask_hsv, {}
    from sim_training.scene.masker import pole_mask_v2
    best = json.loads((HERE.parent / "reports" / "masker_tune.json").read_text())["best"]
    kw = {k: best[k] for k in ("s_drop", "v_drop", "hue_widen", "grow_iters")}
    return (lambda im, c: pole_mask_v2(im, c, **kw)), kw


def one(args):
    src, dst, masker = Path(args[0]), Path(args[1]), args[2]
    from pole_features import FEATURES, mask_features
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "data_log.json", dst / "data_log.json")
    meta = json.loads((src / "metadata.json").read_text()) if (src / "metadata.json").exists() else {}
    color_file = src / "masks" / "pole_color.txt"
    color = color_file.read_text().strip() if color_file.exists() else meta.get("pole_color", "blue")
    if src.name.endswith("_shared") or color not in ("blue", "red"):
        shutil.copy2(src / "pole_features.npy", dst / "pole_features.npy")
        meta["refeature"] = dict(kept="original features (shared / mixed-colour masks)")
        (dst / "metadata.json").write_text(json.dumps(meta))
        return src.name, "kept", 0
    fn, kw = masker_fn(masker)
    crop = int(meta.get("crop_top", LIVE_CROP))
    log = json.loads((src / "data_log.json").read_text())
    out = np.zeros((len(log), FEATURES), np.float32)
    missing = 0
    for i, e in enumerate(log):
        img = cv2.imread(str(src / e["image_path"]))
        if img is None:
            missing += 1
            continue
        img = img[max(0, LIVE_CROP - crop):]
        out[i] = mask_features(fn(img, color))
    np.save(dst / "pole_features.npy", out)
    meta["crop_top"] = LIVE_CROP
    meta["refeature"] = dict(masker=masker, params=kw, from_crop=crop, to_crop=LIVE_CROP, missing_images=missing)
    (dst / "metadata.json").write_text(json.dumps(meta))
    return src.name, f"{color} crop {crop}->{LIVE_CROP}", missing


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--masker", choices=("v1", "v2"), default="v2")
    p.add_argument("--out", default=None)
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    src = ROOT / "il_dataset"
    out = HERE.parent / "data" / (args.out or f"real_{args.masker}")
    trials = [d for d in sorted(src.glob("trial_*")) if (d / "pole_features.npy").exists()]
    jobs = [(str(d), str(out / d.name), args.masker) for d in trials]
    with mp.Pool(args.workers) as pool:
        for name, what, miss in pool.imap_unordered(one, jobs):
            print(name, what, f"missing {miss}" if miss else "", flush=True)
    print(f"wrote {len(jobs)} trials to {out}")


if __name__ == "__main__":
    main()
