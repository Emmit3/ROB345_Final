"""Per-frame cost of masker v1 vs v2 at live resolution (480-row frame, crop 110 -> 370 x 640), 200 real frames."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"d:\My Projects\ROB345_Final\FinalProject")
sys.path.insert(0, str(ROOT))
import sim_training.live_v2 as L   # noqa: E402


def load(trial, n):
    d = ROOT / "il_dataset" / f"trial_{trial:02d}"
    color = (d / "masks" / "pole_color.txt").read_text().strip()
    log = json.loads((d / "data_log.json").read_text())
    idx = np.linspace(0, len(log) - 1, n).astype(int)
    out = []
    for i in idx:
        img = cv2.imread(str(d / log[i]["image_path"]))
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[480 - img.shape[0]:] = img
        out.append((frame, color, log[i]["state"]))
    return out


FRAMES = load(100, 100) + load(45, 100)
REPS = 3
v2 = L.make_v2(L.load_params())


def stats(a):
    a = np.asarray(a) * 1e3
    return dict(mean=round(float(a.mean()), 2), median=round(float(np.median(a)), 2),
                p95=round(float(np.percentile(a, 95)), 2), max=round(float(a.max()), 2))


# (a) one mask call on the live crop, v1 and v2 interleaved per frame
for f, c, _ in FRAMES[:20]:
    L.V1(f[110:], c), v2(f[110:], c)
t1, t2 = [], []
for rep in range(REPS):
    for f, c, _ in FRAMES:
        crop = f[110:]
        order = (0, 1) if rep % 2 == 0 else (1, 0)
        for k in order:
            s = time.perf_counter()
            (L.V1 if k == 0 else v2)(crop, c)
            (t1 if k == 0 else t2).append(time.perf_counter() - s)
d = np.array(t2) - np.array(t1)
print("one mask call (ms):", json.dumps(dict(v1=stats(t1), v2=stats(t2), added=stats(d))))

# (b) the live policy step for `--model rule --cbf 0.10`: SafePolicy(RulePolicy).plan_frame, two mask calls
from pole_flow import build_pole_policy   # noqa: E402
step = {"v1": [], "v2": []}
for rep in range(REPS + 1):
    for name in (("v1", "v2") if rep % 2 == 0 else ("v2", "v1")):
        L.install(name)
        stacks = {c: build_pole_policy("rule", "plain", 0.10, c, "kf")[0] for c in ("red", "blue")}
        times = []
        for f, c, s in FRAMES:
            pol = stacks[c]
            pol.observe_state(s["x"], s["y"])
            t = time.perf_counter()
            pol.plan_frame(f)
            times.append(time.perf_counter() - t)
        if rep > 0:                                   # rep 0 is warm-up
            step[name] += times
L.uninstall()
d = np.array(step["v2"]) - np.array(step["v1"])
print("rule+CBF policy step (ms):", json.dumps(dict(v1=stats(step["v1"]), v2=stats(step["v2"]), added=stats(d))))
print(f"frames {len(FRAMES)} x reps {REPS}; cv2 threads {cv2.getNumThreads()}")
