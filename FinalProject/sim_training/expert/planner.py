"""Privileged expert: knows the true pole positions, plans a path once per course and follows it
with keyboard-style commands like the pilots (forward 0 or 0.2 m/s, sideways -0.2, 0 or +0.2).

Plan: A* on a 4 cm grid around poles inflated by pole radius + guard radius + clearance, preferring
the centre line, with a random per-episode side bias so ambiguous layouts are passed on both sides
(the real demos are ambiguous too). The path is shortened by line of sight.
Follow: at every decision, try the 6 keyboard commands through the motion model (wobble off) for
HORIZON seconds, starting from the drone's true state and its commands still in flight. Drop any
that come within MARGIN of a pole's no-go ring; of the rest pick the one with the most progress
along the path and the least distance from it, with a small cost for switching keys (no chatter).
"""
import heapq

import numpy as np

from sim_training.scene.layouts import CELL, COURSE, SCENE, grid_axes, occupancy

VX, VY = 0.2, 0.2
ACTIONS = np.array([(vx, vy) for vx in (VX, 0.0) for vy in (0.0, VY, -VY)])
CLEARANCES = (0.10, 0.06, 0.03)
HORIZON, DT = 0.8, 0.02
MARGIN = 0.04            # m kept between the guards and a pole in the predictions
W_DEV, W_SWITCH = 8.0, 0.02
MIN_HOLD = 2             # decisions a key stays pressed


def astar(poles, start, inflate, side_bias):
    xs, ys = grid_axes()
    occ = occupancy(poles, inflate)
    si = int(np.clip(round((start[0] - xs[0]) / CELL), 0, len(xs) - 1))
    sj = int(np.clip(round((start[1] - ys[0]) / CELL), 0, len(ys) - 1))
    occ[si, sj] = False
    gx = COURSE["goal_x"]
    goal_ok = (xs[:, None] >= gx) & (np.abs(ys)[None, :] <= COURSE["goal_half"] - 0.06)
    best = {(si, sj): 0.0}
    parent = {}
    heap = [(max(gx - xs[si], 0), 0.0, si, sj)]
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    while heap:
        _, g, i, j = heapq.heappop(heap)
        if g > best.get((i, j), np.inf):
            continue
        if goal_ok[i, j]:
            path = [(i, j)]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            return [(xs[a], ys[b]) for a, b in reversed(path)]
        for di, dj in moves:
            a, b = i + di, j + dj
            if not (0 <= a < len(xs) and 0 <= b < len(ys)) or occ[a, b]:
                continue
            step = CELL * (1.4142 if di and dj else 1.0)
            y = ys[b]
            cost = step * (1 + 0.6 * abs(y) + side_bias * y) * (3.0 if di < 0 else 1.0)
            ng = g + cost
            if ng < best.get((a, b), np.inf):
                best[(a, b)] = ng
                parent[(a, b)] = (i, j)
                heapq.heappush(heap, (ng + max(gx - xs[a], 0), ng, a, b))
    return None


def clear_segment(p, q, poles, inflate):
    if not poles:
        return True
    P = np.array(poles)
    for s in np.linspace(0, 1, max(2, int(np.linalg.norm(np.subtract(q, p)) / 0.02) + 1)):
        pt = np.add(p, s * np.subtract(q, p))
        if np.min(np.linalg.norm(P - pt, axis=1)) < inflate:
            return False
    return True


def shorten(path, poles, inflate):
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not clear_segment(path[i], path[j], poles, inflate):
            j -= 1
        out.append(path[j])
        i = j
    return out


class Expert:
    def __init__(self, poles, start, rng):
        self.poles = poles
        self.rng = rng
        self.side_bias = float(rng.uniform(-0.3, 0.3))
        self.path = None
        for c in CLEARANCES:
            inflate = SCENE["pole_radius_m"] + SCENE["guard_radius_m"] + c
            raw = astar(poles, start, inflate, self.side_bias)
            if raw is not None:
                self.clearance = c
                self.path = np.array(shorten(raw, poles, inflate * 0.97))
                break
        if self.path is None:
            raise RuntimeError("no path; layouts should be feasible")
        end = self.path[-1]
        self.path = np.vstack([self.path, [end[0] + 0.5, end[1]]])
        seg = np.diff(self.path, axis=0)
        self.cum = np.concatenate([[0], np.cumsum(np.linalg.norm(seg, axis=1))])
        self.P = np.array(poles) if poles else np.zeros((0, 2))
        self.hit_r = SCENE["pole_radius_m"] + SCENE["guard_radius_m"]
        self.prev, self.held = 0, MIN_HOLD

    def progress(self, pts):
        """Arc length along the path of the closest point, and the distance to it, for points (N, 2)."""
        a, b = self.path[:-1], self.path[1:]
        ab = b - a
        t = np.clip(np.einsum("nsk,sk->ns", pts[:, None] - a, ab) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
        proj = a + t[..., None] * ab
        d = np.linalg.norm(proj - pts[:, None], axis=-1)
        k = d.argmin(1)
        rows = np.arange(len(pts))
        return self.cum[k] + t[rows, k] * np.linalg.norm(ab[k], axis=1), d[rows, k]

    def rollout(self, motion, t_now):
        """Positions (actions, steps, 2) over HORIZON for each candidate command, wobble off."""
        n = int(HORIZON / DT)
        times = t_now + DT * np.arange(n)
        old = np.array([motion.acting(t) for t in times])                      # commands already in flight
        new_on = times[:, None] >= t_now + motion.delay[None, :]               # (n, 2) new command acting
        pos = np.repeat(motion.pos[None], len(ACTIONS), 0)
        v = np.repeat(motion.v[None], len(ACTIONS), 0)
        a = np.repeat(motion.a[None], len(ACTIONS), 0)
        out = np.empty((len(ACTIONS), n, 2))
        for k in range(n):
            u = np.where(new_on[k], ACTIONS, old[k])
            acc = motion.wn ** 2 * (motion.g * u - v) - 2 * motion.zeta * motion.wn * a
            a = a + DT * acc
            v = v + DT * a
            pos = pos + DT * motion.to_world(v)
            out[:, k] = pos
        return out

    def act(self, motion, t_now):
        traj = self.rollout(motion, t_now)
        if len(self.P):
            gap = np.linalg.norm(traj[:, :, None] - self.P[None, None], axis=-1).min(axis=(1, 2)) - self.hit_r
        else:
            gap = np.full(len(ACTIONS), np.inf)
        s, d = self.progress(traj[:, -1])
        cost = -s + W_DEV * d ** 2 + W_SWITCH * (np.arange(len(ACTIONS)) != self.prev)
        if self.held < MIN_HOLD:
            cost[np.arange(len(ACTIONS)) != self.prev] += 1e3        # keep the key pressed a little longer
        safe = gap > MARGIN
        choice = int(np.argmin(np.where(safe, cost, np.inf))) if safe.any() else int(np.argmax(gap))
        self.held = self.held + 1 if choice == self.prev else 1
        self.prev = choice
        return ACTIONS[choice].copy()
