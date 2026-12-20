"""World pole layout per demo trial, from the same Kalman tracker. python layouts.py <FinalProject> <out json> trial..."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))
from safety_filter import PoleTracker  # noqa: E402
from pole_map import track_positions  # noqa: E402

out = {}
for name in sys.argv[3:]:
    d = ROOT / "il_dataset" / name
    log = json.loads((d / "data_log.json").read_text())
    xs, ys = track_positions(log)
    tr = PoleTracker()
    seen = {}
    for i, e in enumerate(log):
        m = cv2.imread(str(d / "masks" / f"{Path(e['image_path']).stem}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        tr.update(m, float(xs[i]), float(ys[i]))
        for t in tr.confirmed():
            seen[id(t)] = (t["p"].copy(), float(np.trace(t["P"])))
    pts = [p for p, _ in seen.values()]
    # merge tracks within 0.2 m
    merged = []
    for p in pts:
        for g in merged:
            if np.linalg.norm(g["c"] - p) < 0.2:
                g["m"].append(p); g["c"] = np.mean(g["m"], 0); break
        else:
            merged.append(dict(c=p, m=[p]))
    poles = sorted([[round(float(g["c"][0]), 2), round(float(g["c"][1]), 2)] for g in merged])
    out[name] = dict(poles=poles, end=[round(float(xs[-1]), 2), round(float(ys[-1]), 2)])
    print(name, len(poles), poles, flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
