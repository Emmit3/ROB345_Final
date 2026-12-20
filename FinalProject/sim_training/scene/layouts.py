"""Random pole layouts for the course, with a feasibility check (the drone, guards included, can reach
the goal box). Motifs mimic what the real course had: single poles, slaloms, gates and tight rows
(real run 25 had five poles about 20 cm apart) that must be flown around.
"""
import json
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENE = json.loads((HERE / "scene.json").read_text(encoding="utf-8"))
COURSE = SCENE["course"]
CELL = 0.04
GRID_X = (-0.3, 3.35)
GRID_Y = (-1.6, 1.6)
MOTIFS = ("singles", "slalom", "gate", "row", "mixed", "empty")
MOTIF_P = (0.25, 0.2, 0.15, 0.2, 0.15, 0.05)
ROTATE_DEG = dict(slalom=15.0, gate=30.0, row=40.0)     # random orientation of each pattern about its centre


def grid_axes():
    xs = np.arange(GRID_X[0], GRID_X[1] + 1e-9, CELL)
    ys = np.arange(GRID_Y[0], GRID_Y[1] + 1e-9, CELL)
    return xs, ys


def occupancy(poles, inflate):
    """Grid of cells whose centre is within `inflate` of a pole centre."""
    xs, ys = grid_axes()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    occ = np.zeros(X.shape, bool)
    for px, py in poles:
        occ |= (X - px) ** 2 + (Y - py) ** 2 < inflate ** 2
    return occ


def feasible(poles, inflate=None):
    inflate = inflate or SCENE["pole_radius_m"] + SCENE["guard_radius_m"] + 0.02
    occ = occupancy(poles, inflate)
    xs, ys = grid_axes()
    start = (int(round((0 - GRID_X[0]) / CELL)), int(round((0 - GRID_Y[0]) / CELL)))
    if occ[start]:
        return False
    goal = (xs[:, None] >= COURSE["goal_x"] - 0.05) & (np.abs(ys)[None, :] <= COURSE["goal_half"] - 0.05)
    seen = np.zeros_like(occ)
    seen[start] = True
    q = deque([start])
    while q:
        i, j = q.popleft()
        if goal[i, j]:
            return True
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < occ.shape[0] and 0 <= b < occ.shape[1] and not occ[a, b] and not seen[a, b]:
                seen[a, b] = True
                q.append((a, b))
    return False


def _singles(rng, x0, x1):
    n = rng.integers(1, 5)
    xs = np.sort(rng.uniform(x0, x1, n))
    return [(x, float(np.clip(rng.normal(0, 0.3), -0.8, 0.8))) for x in xs]


def _slalom(rng, x0, x1):
    n = rng.integers(3, 6)
    gap = rng.uniform(0.45, 0.8)
    start = rng.uniform(x0, max(x0, x1 - gap * (n - 1)))
    off, sign = rng.uniform(0.04, 0.25), rng.choice([-1, 1])
    centre = rng.normal(0, 0.1)
    return [(start + i * gap, centre + sign * (-1) ** i * off) for i in range(n) if start + i * gap <= x1 + 0.2]


def _gate(rng, x0, x1):
    width = rng.uniform(0.38, 0.65)              # centre-to-centre; the drone needs > ~0.35
    x, yc = rng.uniform(x0, x1), rng.normal(0, 0.2)
    poles = [(x, yc - width / 2), (x, yc + width / 2)]
    if rng.random() < 0.5:                       # sometimes a second gate behind
        x2 = x + rng.uniform(0.6, 1.0)
        if x2 <= x1 + 0.2:
            yc2 = yc + rng.normal(0, 0.25)
            poles += [(x2, yc2 - width / 2), (x2, yc2 + width / 2)]
    return poles


def _row(rng, x0, x1):
    n = rng.integers(3, 7)
    spacing = rng.uniform(0.22, 0.42)
    x, yc = rng.uniform(x0, x1), rng.normal(0, 0.35)
    ys = yc + (np.arange(n) - (n - 1) / 2) * spacing
    return [(x + rng.normal(0, 0.03), float(y)) for y in ys]


def _min_gap_ok(poles, min_gap=0.15):
    p = np.array(poles)
    if len(p) < 2:
        return True
    d = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(len(p)) * 9
    return d.min() >= min_gap


def _motif(name, rng, x0, x1):
    poles = globals()[f"_{name}"](rng, x0, x1)
    m = ROTATE_DEG.get(name, 0.0)
    if m and len(poles) > 1:
        th = np.radians(rng.uniform(-m, m))
        P = np.array(poles, float)
        c = P.mean(0)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        poles = [tuple(q) for q in (P - c) @ R.T + c]
    return poles


def random_layout(rng, max_poles=8, tries=200):
    """Returns (poles [(x, y)], motif name). Always feasible."""
    x0, x1 = COURSE["x_min"], COURSE["x_max"]
    for _ in range(tries):
        motif = rng.choice(MOTIFS, p=MOTIF_P)
        if motif == "empty":
            return [], "empty"
        if motif == "mixed":
            split = rng.uniform(1.3, 2.0)
            a, b = rng.choice(["singles", "slalom", "gate", "row"], 2)
            poles = _motif(a, rng, x0, split - 0.3) + _motif(b, rng, split + 0.2, x1)
        else:
            poles = _motif(motif, rng, x0, x1)
        poles = [(float(x), float(y)) for x, y in poles
                 if x0 - 0.1 <= x <= x1 + 0.2 and abs(y) <= COURSE["y_half"]]
        if len(poles) > max_poles or not _min_gap_ok(poles):
            continue
        if feasible(poles):
            return poles, str(motif)
    return [], "empty"
