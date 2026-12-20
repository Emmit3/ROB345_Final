"""Contention-robust timing: per frame, min of N interleaved runs, v1 vs v2, live crop (370 x 640), 200 frames.
Also the rule+CBF policy step (2 mask calls) as min of N per frame."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"d:\My Projects\ROB345_Final\FinalProject")
sys.path.insert(0, str(ROOT))
import sim_training.live_v2 as L   # noqa: E402

N = 5


def load(trial, n):
    d = ROOT / "il_dataset" / f"trial_{trial:02d}"
    color = (d / "masks" / "pole_color.txt").read_text().strip()
    log = json.loads((d / "data_log.json").read_text())
    out = []
    for i in np.linspace(0, len(log) - 1, n).astype(int):
        img = cv2.imread(str(d / log[i]["image_path"]))
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[480 - img.shape[0]:] = img
        out.append((frame, color, log[i]["state"]))
    return out


FRAMES = load(100, 100) + load(45, 100)
v2 = L.make_v2(L.load_params())


def stats(a):
    a = np.asarray(a) * 1e3
    return dict(mean=round(float(a.mean()), 2), median=round(float(np.median(a)), 2),
                p95=round(float(np.percentile(a, 95)), 2), max=round(float(a.max()), 2))


def mask_timing():
    b1, b2 = [], []
    for f, c, _ in FRAMES:
        crop = f[110:]
        t1, t2 = [], []
        for r in range(N):
            for k in ((0, 1) if r % 2 == 0 else (1, 0)):
                s = time.perf_counter()
                (L.V1 if k == 0 else v2)(crop, c)
                (t1 if k == 0 else t2).append(time.perf_counter() - s)
        b1.append(min(t1))
        b2.append(min(t2))
    return dict(v1=stats(b1), v2=stats(b2), added=stats(np.array(b2) - np.array(b1)))


def step_timing():
    from pole_flow import build_pole_policy
    best = {}
    for name in ("v1", "v2"):
        L.install(name)
        stacks = {c: build_pole_policy("rule", "plain", 0.10, c, "kf")[0] for c in ("red", "blue")}
        out = []
        for f, c, s in FRAMES:
            pol = stacks[c]
            pol.observe_state(s["x"], s["y"])
            ts = []
            for _ in range(N):
                t = time.perf_counter()
                pol.plan_frame(f)
                ts.append(time.perf_counter() - t)
            out.append(min(ts))
        best[name] = out
    L.uninstall()
    return dict(v1=stats(best["v1"]), v2=stats(best["v2"]), added=stats(np.array(best["v2"]) - np.array(best["v1"])))


for f, c, _ in FRAMES[:20]:
    L.V1(f[110:], c), v2(f[110:], c)
print(f"default cv2 threads ({cv2.getNumThreads()}), min of {N} per frame, 200 frames")
print(" one mask call (ms):", json.dumps(mask_timing()))
print(" rule+CBF step (ms):", json.dumps(step_timing()), flush=True)
cv2.setNumThreads(1)
print("cv2 single thread")
print(" one mask call (ms):", json.dumps(mask_timing()))
print(" rule+CBF step (ms):", json.dumps(step_timing()), flush=True)
