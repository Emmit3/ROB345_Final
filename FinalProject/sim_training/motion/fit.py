"""Fit the second-order motion model to every demo flight; write pooled values and the 10th-90th
percentile spread to params.json (the per-episode randomization ranges).

    python -m sim_training.motion.fit
"""
import json
from pathlib import Path

import numpy as np

from sim_training.motion.model import HERE, load_params

ROOT = HERE.parents[1]
GRID = 0.01
WN = np.array([3.5, 4.5, 5.5, 6.5, 7.5, 9.0, 11.0])
ZETA = np.array([0.3, 0.4, 0.5, 0.6, 0.75, 0.9])
DELAY = np.arange(0.0, 0.21, 0.02)


def flight(log):
    t = np.array([e["timestamp"] for e in log])
    u = np.array([e["action"][:2] for e in log], float)
    yaw = np.radians([e["state"]["yaw"] for e in log])
    vx, vy = np.array([e["state"]["vx"] for e in log]), np.array([e["state"]["vy"] for e in log])
    v = np.stack([np.cos(yaw) * vx + np.sin(yaw) * vy, -np.sin(yaw) * vx + np.cos(yaw) * vy], 1)
    return t, u, v


def unit_responses(t, u_axis):
    """Response to the command with gain 1 for every (wn, zeta, delay); shape (params, frames)."""
    grid = np.arange(t[0], t[-1] + GRID, GRID)
    idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
    ug = u_axis[idx]
    m = np.clip(np.round((t - t[0]) / GRID).astype(int), 0, len(grid) - 1)
    W, Z, D = np.meshgrid(WN, ZETA, DELAY, indexing="ij")
    W, Z, D = W.ravel(), Z.ravel(), np.round(D.ravel() / GRID).astype(int)
    pad = int(D.max()) + 1
    up = np.concatenate([np.full(pad, ug[0]), ug])
    v = np.zeros(len(W)); a = np.zeros(len(W)); out = np.empty((len(grid), len(W)))
    for k in range(len(grid)):
        out[k] = v
        acc = W ** 2 * (up[pad + k - D] - v) - 2 * Z * W * a
        a = a + GRID * acc
        v = v + GRID * a
    return out[m].T, (W, Z, D * GRID)


def fit_flight(t, u, v):
    res = {}
    for ax, name in ((0, "forward"), (1, "lateral")):
        if np.abs(u[:, ax]).max() < 1e-6:
            continue
        F, (W, Z, D) = unit_responses(t, u[:, ax])
        y = v[:, ax] - v[0, ax] * 0          # starts from hover (v ~ 0)
        g = (F @ y) / np.maximum((F * F).sum(1), 1e-9)
        err = ((g[:, None] * F - y[None]) ** 2).mean(1)
        b = int(err.argmin())
        res[name] = dict(gain=float(g[b]), wn=float(W[b]), zeta=float(Z[b]), delay_s=float(D[b]),
                         wobble_std=float(np.sqrt(err[b])))
    return res


def main():
    fits = []
    for d in sorted((ROOT / "il_dataset").glob("trial_*")):
        num = d.name.split("_")[1]
        if not num.isdigit() or int(num) < 39 or d.name.endswith("_shared"):
            continue                                  # continuous own-drone flights only
        log = json.loads((d / "data_log.json").read_text())
        t, u, v = flight(log)
        if len(t) < 100:
            continue
        r = fit_flight(t, u, v)
        if len(r) == 2:
            fits.append(r)
            print(d.name, {a: {k: round(x, 3) for k, x in b.items()} for a, b in r.items()}, flush=True)
    params = load_params()
    for name in ("forward", "lateral"):
        for k in ("gain", "wn", "zeta", "delay_s", "wobble_std"):
            vals = np.array([f[name][k] for f in fits])
            params[name][k] = round(float(np.median(vals)), 4)
            params[name]["range"][k] = [round(float(np.percentile(vals, 10)), 4), round(float(np.percentile(vals, 90)), 4)]
    params["source"] = f"motion/fit.py: per-flight second-order fits on {len(fits)} own demo flights (trials 39+); value = median, range = 10th-90th percentile"
    (HERE / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(json.dumps({n: params[n] for n in ("forward", "lateral")}, indent=1))


if __name__ == "__main__":
    main()
