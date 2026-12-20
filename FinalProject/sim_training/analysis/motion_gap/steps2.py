import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[2])
import motion_gap as mg
mg.ROOT = Path(sys.argv[1])
names = [f"trial_{i:02d}" for i in range(39, 69)] + sorted(p.name for p in (mg.ROOT/"il_dataset").glob("trial_*") if p.name.split("_")[1].isdigit() and int(p.name.split("_")[1]) >= 69)
D = mg.demo_segments(names)
R = [s for s in mg.real_segments([f"run_{i:02d}" for i in range(1, 30)]) if s["name"] not in ("run_01","run_11","run_12")]
models = {"sim": (dict(gains=.98, taus=.1, delays=3/17.7), 1),
          "fit1": (dict(gains=1.0, taus=.15, delays=.16), 1),
          "fit2": (dict(gains=.96, wn=6., zeta=.5, delays=.06), 2)}
tt = np.arange(-0.2, 1.2, 0.02)
def collect(segs, before=0.4, after=1.2, thresh=0.15):
    out = {k: [] for k in ["meas", *models]}
    for s in segs:
        preds = {k: mg.predict(s, 1, p, o) for k, (p, o) in models.items()}
        u = s["u"][:, 1]; tc = s["t_cmd"]
        for k in range(1, len(u)):
            du = u[k] - u[k-1]
            if abs(du) < thresh: continue
            pre = (tc >= tc[k]-before) & (tc < tc[k]); post = (tc > tc[k]) & (tc <= tc[k]+after)
            if np.any(np.abs(u[pre]-u[k-1]) > .02) or np.any(np.abs(u[post]-u[k]) > .02): continue
            tm = s["t_meas"] - tc[k]
            if tm[0] > tt[0] or tm[-1] < tt[-1]: continue
            for key, sig in [("meas", s["v"][:, 1])] + [(m, preds[m]) for m in models]:
                vm = np.interp(tt, tm, sig); out[key].append((vm - vm[tt <= 0][-1]) / du)
    return {k: np.array(v) for k, v in out.items()}
res = {}
for label, segs in (("demo", D), ("real", R)):
    c = collect(segs)
    n = len(c["meas"])
    def t50(curve): return float(tt[np.argmax(curve >= .5)])
    row = {k: dict(mean=c[k].mean(0).tolist(), t50=t50(c[k].mean(0)), peak=float(c[k].mean(0).max())) for k in c} if n else {}
    if n: row["meas"]["p25"] = np.percentile(c["meas"], 25, 0).tolist(); row["meas"]["p75"] = np.percentile(c["meas"], 75, 0).tolist()
    res[label] = dict(n=n, **row)
    print(label, n, {k: (round(row[k]["t50"], 2), round(row[k]["peak"], 2)) for k in row} if n else "")
res["t"] = tt.tolist()
Path(sys.argv[3]).write_text(json.dumps(res))
