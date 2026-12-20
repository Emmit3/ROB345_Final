"""How real mask features differ from 'true' features (the offline map projected into each frame).

Per flight: solve the map (flow-deck scale corrected), project it with the logged pose and attitude,
compute pole_features on both masks (same resolution, same guard zone) and compare strip by strip.

    python -m sim_training.scene.feature_gap --trials 40 45 50 ... [--out reports/feature_gap.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pole_features import BINS, mask_features
from sim_training.scene import map_solve as ms
from sim_training.scene.map_check import guard_zone, projected
from sim_training.scene.pole_camera import PoleCamera

REPORTS = Path(__file__).resolve().parents[1] / "reports"
STEP = 2


def trial_name(t):
    d = next(iter(sorted((ms.ROOT / "il_dataset").glob(f"trial_{t:02d}*"))), None)
    return d.name if d else None


def flight_gap(name, cam, zone, bb, rad):
    frames, _ = ms.load_flight(ms.ROOT / "il_dataset" / name)
    poles, _, k = ms.solve_scaled(frames, blue_bottom=bb, radius=rad)
    rows = []
    for f in frames:
        real = (f["mask"][::STEP, ::STEP] > 0)[:cam.shape[0]]
        glitch = real.mean() > 0.35
        true = projected(cam, f, poles) & ~zone
        real = real & ~zone
        fr, ft = mask_features(real.astype(np.uint8)), mask_features(true.astype(np.uint8))
        rows.append((fr, ft, glitch))
    return rows, k, len(poles)


def summarize(rows):
    fr = np.array([r[0] for r in rows]); ft = np.array([r[1] for r in rows]); gl = np.array([r[2] for r in rows])
    fr, ft = fr[~gl], ft[~gl]
    occ_r, occ_t = fr[:, :BINS] > 0, ft[:, :BINS] > 0
    both = occ_r & occ_t
    cov_ratio = fr[:, :BINS][both] / np.maximum(ft[:, :BINS][both], 1e-6)
    base_err = fr[:, BINS:][both] - ft[:, BINS:][both]
    return dict(frames=int(len(fr)), glitch_frames=float(gl.mean()),
                strip_recall=float(both.sum() / max(occ_t.sum(), 1)),        # true pole strips the real mask found
                strip_precision=float(both.sum() / max(occ_r.sum(), 1)),     # real pole strips with a pole behind
                coverage_ratio_median=float(np.median(cov_ratio)) if len(cov_ratio) else None,
                coverage_ratio_p25_p75=[float(np.percentile(cov_ratio, 25)), float(np.percentile(cov_ratio, 75))] if len(cov_ratio) else None,
                base_err_median=float(np.median(base_err)) if len(base_err) else None,
                base_abs_err_median=float(np.median(np.abs(base_err))) if len(base_err) else None,
                strip_agree=float((occ_r == occ_t).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, nargs="+", required=True)
    p.add_argument("--blue-bottom", type=float, default=0.11)
    p.add_argument("--radius", type=float, default=0.053)
    p.add_argument("--out", type=Path, default=REPORTS / "feature_gap.json")
    args = p.parse_args()
    cam = PoleCamera(step=STEP)
    cam.scene["blue_bottom_m"], cam.scene["pole_radius_m"] = args.blue_bottom, args.radius
    zone = guard_zone(cam)
    per, allrows = {}, []
    for t in args.trials:
        name = trial_name(t)
        if name is None:
            continue
        rows, k, n = flight_gap(name, cam, zone, args.blue_bottom, args.radius)
        s = summarize(rows)
        s.update(flow_scale=round(k, 3), poles=n)
        per[name] = s
        allrows += rows
        print(name, json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in s.items()}), flush=True)
    total = summarize(allrows)
    print("ALL", json.dumps(total))
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(dict(all=total, flights=per, blue_bottom=args.blue_bottom, radius=args.radius), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
