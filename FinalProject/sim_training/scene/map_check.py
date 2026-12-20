"""Project a solved pole map into every frame of its flight and compare with the real mask.

Gives (1) how well the map explains the real masks (overlap), (2) the pole shape (base height,
radius) and tilt conventions that explain them best, (3) the real masks' errors against the
geometry: projected pole pixels the mask missed, and mask pixels with no pole behind them.

    python -m sim_training.scene.map_check fit trial_45 trial_50 trial_100      # shape grid search
    python -m sim_training.scene.map_check overlay trial_45                     # reports/map_overlay_*.jpg
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from sim_training.scene import map_solve as ms
from sim_training.scene.pole_camera import PoleCamera

ROOT = ms.ROOT
REPORTS = Path(__file__).resolve().parents[1] / "reports"
STEP = 2


def guard_zone(cam):
    z = np.zeros(cam.shape, bool)
    for g in cam.guards:
        z |= g
    return cv2.dilate(z.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def projected(cam, frame, poles, pitch_sign=1, roll_sign=1):
    st = frame["state"]
    cam.guard = np.zeros(cam.shape, bool)
    return cam.mask((frame["x"], frame["y"], frame["z"]), [tuple(p["p"]) for p in poles], st.get("yaw", 0.0),
                    -pitch_sign * st.get("pitch", 0.0), -roll_sign * st.get("roll", 0.0))


def compare(frames, poles, cam, zone, **kw):
    inter = union = proj_px = real_px = 0
    per = []
    for f in frames:
        real = (f["mask"][::STEP, ::STEP] > 0)[:cam.shape[0]]
        if real.mean() > 0.35:
            continue
        pm = projected(cam, f, poles, **kw)
        real, pm = real & ~zone, pm & ~zone
        i, u = (real & pm).sum(), (real | pm).sum()
        inter += i; union += u; proj_px += pm.sum(); real_px += real.sum()
        if u > 50:
            per.append(i / u)
    return dict(iou=inter / max(union, 1), missed=1 - inter / max(proj_px, 1), extra=1 - inter / max(real_px, 1),
                frame_iou_median=float(np.median(per)) if per else 0.0)


def fit(args):
    cam = PoleCamera(step=STEP)
    zone = guard_zone(cam)
    rows = []
    for ps in (1,):
        for rs in (1,):
            for bb in (0.02, 0.05, 0.08, 0.11):
                for rad in (0.045, 0.053):
                    cam.scene["blue_bottom_m"], cam.scene["pole_radius_m"] = bb, rad
                    res = []
                    for t in args.trials:
                        fr = ms.load_flight(ROOT / "il_dataset" / t)[0]
                        poles, _, _ = ms.solve_scaled(fr, blue_bottom=bb, radius=rad)
                        res.append(compare(fr, poles, cam, zone, pitch_sign=ps, roll_sign=rs))
                    row = dict(pitch_sign=ps, roll_sign=rs, blue_bottom=bb, radius=rad,
                               iou=float(np.mean([r["iou"] for r in res])),
                               missed=float(np.mean([r["missed"] for r in res])),
                               extra=float(np.mean([r["extra"] for r in res])))
                    rows.append(row)
                    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    best = max(rows, key=lambda r: r["iou"])
    print("BEST", best)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "map_shape_fit.json").write_text(json.dumps(dict(rows=rows, best=best), indent=1), encoding="utf-8")


def overlay(args):
    cam = PoleCamera(step=1)
    best = json.loads((REPORTS / "map_shape_fit.json").read_text())["best"] if (REPORTS / "map_shape_fit.json").exists() else {}
    bb, rad = best.get("blue_bottom", ms.SCENE["blue_bottom_m"]), best.get("radius", ms.SCENE["pole_radius_m"])
    cam.scene["blue_bottom_m"], cam.scene["pole_radius_m"] = bb, rad
    for t in args.trials:
        frames, meta = ms.load_flight(ROOT / "il_dataset" / t)
        poles, _, k = ms.solve_scaled(frames, blue_bottom=bb, radius=rad)
        print(t, "flow-deck scale", round(k, 3))
        pick = np.linspace(10, len(frames) - 30, 6).astype(int)
        tiles = []
        for k in pick:
            f = frames[k]
            img = cv2.imread(str(ROOT / "il_dataset" / t / f["image"]))[ms.CROP - meta["crop_top"]:]
            pm = projected(cam, f, poles, best.get("pitch_sign", 1), best.get("roll_sign", 1))
            real = f["mask"] > 0
            out = img.copy()
            out[real] = (0.5 * out[real] + 0.5 * np.array([0, 140, 255])).astype(np.uint8)       # orange: real mask
            edge = cv2.morphologyEx(pm.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            out[edge] = (255, 255, 0)                                                               # cyan: projected map
            cv2.putText(out, f"{t} frame {f['i']}  x {f['x']:.2f} y {f['y']:+.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
            tiles.append(out)
        grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in (0, 3)])
        path = REPORTS / f"map_overlay_{t}.jpg"
        cv2.imwrite(str(path), cv2.resize(grid, None, fx=.5, fy=.5))
        print("saved", path, f"({len(poles)} poles)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("fit", "overlay"))
    p.add_argument("trials", nargs="+")
    args = p.parse_args()
    globals()[args.what](args)


if __name__ == "__main__":
    main()
