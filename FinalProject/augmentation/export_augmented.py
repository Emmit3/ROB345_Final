"""
export_augmented.py - write augmented copies of each trial to disk.

This is the OFFLINE alternative to augmenting on the fly inside the training loader. Use one or
the other for the same effects; stacking both applies the augmentation twice.

Each copy is a full trial folder with the same layout as the original, so existing loaders work:
    out/trial_00_aug00/images/frame_000000.jpg ...
    out/trial_00_aug00/data_log.json     (same entries/labels; image_path -> "images/<name>")
    out/trial_00_aug00/metadata.json     (original metadata + source_trial, aug_seed, aug_params)
    out/manifest.json                    (which copies belong to which source trial, and split)

One set of augmentation parameters is sampled per copy and applied to the whole trial: the poles
keep one color for the whole video, lighting and camera roll drift smoothly, sensor noise is
independent per frame. Labels are copied unchanged (all effects are label-safe, rotation is small).

IMPORTANT: copies of a trial must stay in the same split as their source trial. Use
`source_trial` in each metadata.json (or manifest.json) to group them. With --fold, only
TRAINING trials are augmented and the split is recorded in the manifest.

Example:
    python export_augmented.py --data "data/trial_*" --out data_aug --copies 3 --folds 5 --fold 0
"""
import argparse
import glob
import json
import random
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from augment import ClipAugment, fit_to_size, pole_mask_hsv

CHUNK = 64   # frames held in memory at once


def split_trials(dirs, folds, fold, seed):
    """Identical to train.py, so the same --folds/--fold/--seed give the same split."""
    dirs = sorted(dirs)
    random.Random(seed).shuffle(dirs)
    val = dirs[fold::folds]
    train = [d for d in dirs if d not in val]
    return train, val


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _load_mask(src, name, raw):
    mp = src / "masks" / (Path(name).stem + ".png")
    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.exists() else None
    return m if m is not None else pole_mask_hsv(raw)      # slow fallback if masks aren't cached


def export_one(job):
    cv2.setNumThreads(1)
    src, dst, aug_idx, seed_key, cfg = job
    src, dst = Path(src), Path(dst)
    tmp = dst.with_name(dst.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "images").mkdir(parents=True)

    log = json.load(open(src / "data_log.json"))
    rng = np.random.default_rng(seed_key)
    aug = ClipAugment(strength=cfg["strength"], p_rotate=cfg["p_rotate"], max_rot_deg=cfg["max_rot"])
    P = aug.sample(rng)
    fit = dict(size=tuple(cfg["size"]), mode=cfg["resize_mode"]) if cfg["fit"] else None

    n, new_log, shape = len(log), [], None
    for s in range(0, n, CHUNK):
        entries = log[s:s + CHUNK]
        frames, masks, names = [], [], []
        for e in entries:
            name = Path(e["image_path"]).name
            raw = cv2.imread(str(src / "images" / name))
            if raw is None:
                raise FileNotFoundError(src / "images" / name)
            m = _load_mask(src, name, raw)
            if fit:
                raw, m = fit_to_size(raw, **fit), fit_to_size(m, **fit)
            frames.append(raw), masks.append(m), names.append(name)
        times = [(s + k) / (n - 1) if n > 1 else 0.0 for k in range(len(entries))]
        out, _ = aug(frames, masks, rng, params=P, times=times)
        for e, name, img in zip(entries, names, out):
            cv2.imwrite(str(tmp / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            ne = dict(e)
            ne["image_path"] = f"images/{name}"
            new_log.append(ne)
            shape = img.shape

    json.dump(new_log, open(tmp / "data_log.json", "w"))
    meta = json.load(open(src / "metadata.json")) if (src / "metadata.json").exists() else {}
    meta.update(
        augmented=True, source_trial=src.name, aug_index=aug_idx, aug_seed=list(seed_key),
        aug_params=P, exported_image_shape=list(shape),
        exported_fit=({"size": list(fit["size"]), "mode": fit["mode"]} if fit else None),
        note="crop_top/image_shape above (if present) describe the ORIGINAL frames",
    )
    json.dump(meta, open(tmp / "metadata.json", "w"), indent=2, default=_jsonable)
    tmp.rename(dst)          # a trial folder only appears under its final name once complete
    return dst.name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help='glob of ORIGINAL trial folders, e.g. "data/trial_*"')
    ap.add_argument("--out", required=True, help="output folder for augmented copies")
    ap.add_argument("--copies", type=int, default=3, help="augmented copies per trial")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold", type=int, default=None,
                    help="if set, augment only the TRAINING trials of this fold (same split as train.py)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, nargs=2, default=[370, 640], metavar=("H", "W"))
    ap.add_argument("--resize-mode", choices=["crop_top", "resize"], default="crop_top")
    ap.add_argument("--no-fit", action="store_true", help="keep original frame sizes (no crop/resize)")
    ap.add_argument("--strength", type=float, default=1.0, help="lighting strength")
    ap.add_argument("--p-rotate", type=float, default=0.5, help="probability a copy gets camera-roll wobble")
    ap.add_argument("--max-rot", type=float, default=4.0, help="max roll angle in degrees")
    ap.add_argument("--overwrite", action="store_true", help="re-export copies that already exist")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dirs = []
    for d in sorted(glob.glob(a.data)):
        d = Path(d)
        if not d.is_dir():
            continue
        mp = d / "metadata.json"
        if mp.exists() and json.load(open(mp)).get("augmented"):
            continue                                   # never augment an augmented copy
        dirs.append(str(d))
    print(f"{len(dirs)} source trials")

    if a.fold is not None:
        train, val = split_trials(dirs, a.folds, a.fold, a.seed)
        to_aug, split_of = train, {**{d: "train" for d in train}, **{d: "val" for d in val}}
        print(f"fold {a.fold}/{a.folds}: augmenting {len(train)} training trials; "
              f"{len(val)} validation trials stay un-augmented")
    else:
        to_aug, split_of = dirs, {}
        print("no --fold given: augmenting ALL trials. Split by source_trial before training!")

    cfg = dict(strength=a.strength, p_rotate=a.p_rotate, max_rot=a.max_rot,
               size=a.size, resize_mode=a.resize_mode, fit=not a.no_fit)
    index_of = {d: i for i, d in enumerate(dirs)}      # stable seeds, independent of the fold

    jobs, groups = [], {}
    for d in dirs:
        groups[Path(d).name] = dict(original=str(Path(d).resolve()), split=split_of.get(d), augmented=[])
    for d in to_aug:
        name = Path(d).name
        for k in range(a.copies):
            dst = out / f"{name}_aug{k:02d}"
            groups[name]["augmented"].append(str(dst.resolve()))
            if dst.exists():
                if not a.overwrite:
                    continue
                shutil.rmtree(dst)
            jobs.append((d, str(dst), k, (a.seed, index_of[d], k), cfg))
    print(f"{len(jobs)} copies to write ({sum(len(g['augmented']) for g in groups.values()) - len(jobs)} already exist)")

    if a.workers <= 1:
        for i, job in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {export_one(job)}", flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(export_one, j) for j in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                print(f"[{i}/{len(jobs)}] {f.result()}", flush=True)

    json.dump(dict(settings=vars(a), groups=groups), open(out / "manifest.json", "w"), indent=2)
    print(f"done. manifest: {out / 'manifest.json'}")


if __name__ == "__main__":
    main()