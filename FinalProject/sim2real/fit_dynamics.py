"""System ID: fit how a velocity command becomes velocity, from the logged real flights.

Model (continuous time, one axis at a time):
    dv/dt = (g * u(t - D) - v) / tau
where
    v    measured velocity (state.vx or state.vy, from the Flow deck estimator)
    u    commanded velocity (action[0] or action[1]), held constant between frames
    D    delay between sending a command and it starting to act, s
    g    gain: the speed the drone settles at per unit commanded
    tau  lag time constant, s: after tau, 63% of a step is done

Method:
    1. Put every trial on a uniform 5 ms grid (frames arrive at ~16-20 Hz, unevenly).
       Commands are held between frames; segments split where the log has a gap > 0.2 s.
    2. For each (tau, D) on a grid, simulate v from the COMMANDS ONLY, starting at the
       logged velocity of the segment's first frame. g is solved exactly (least squares)
       because v is linear in g once tau and D are fixed.
    3. Score = RMS error between simulated and logged v at the logged frame times,
       on training trials. Pick the best (tau, D). Report the same error on held-out trials.
Axes are fit and reported separately (they need not match).

Run: python sim2real/fit_dynamics.py           (numpy only)
"""

import glob
import json
from pathlib import Path

import numpy as np

H = 0.005                     # grid step, s
GAP = 0.2                     # split segments at log gaps longer than this, s
ROOT = Path(__file__).resolve().parents[1]


def load_segments(rotate):
    """Per trial: list of segments, each dict with t (s), u (N,2), v (N,2) at log frames."""
    trials = {}
    for f in sorted(glob.glob(str(ROOT / "il_dataset/trial_*/data_log.json"))):
        log = json.load(open(f))
        t = np.array([e["timestamp"] for e in log])
        u = np.array([e["action"][:2] for e in log], dtype=float)
        v = np.array([[e["state"]["vx"], e["state"]["vy"]] for e in log])
        if rotate:   # body-frame command -> world frame, yaw logged in degrees
            yaw = np.radians([e["state"]["yaw"] for e in log])
            c, s = np.cos(yaw), np.sin(yaw)
            u = np.stack([c * u[:, 0] - s * u[:, 1], s * u[:, 0] + c * u[:, 1]], 1)
        cuts = np.flatnonzero(np.diff(t) > GAP) + 1
        segs = []
        for idx in np.split(np.arange(len(t)), cuts):
            if len(idx) > 20:
                segs.append(dict(t=t[idx] - t[idx[0]], u=u[idx], v=v[idx]))
        trials[Path(f).parent.name] = segs
    return trials


def to_grid(seg):
    """Zero-order-hold command on the 5 ms grid, and the grid index of every log frame."""
    n = int(seg["t"][-1] / H) + 1
    grid_t = np.arange(n) * H
    frame_of = np.searchsorted(seg["t"], grid_t, side="right") - 1      # latest frame at each grid time
    return seg["u"][frame_of], np.round(seg["t"] / H).astype(int).clip(max=n - 1)


def simulate_parts(u_grid, frames, v0, tau, delay_steps):
    """Return (free, forced) at the log frames: v = free + g * forced.
    free = decay of the initial velocity, forced = response to the delayed command with g = 1."""
    a = np.exp(-H / tau)
    u_d = np.concatenate([np.zeros(delay_steps), u_grid[:len(u_grid) - delay_steps]]) if delay_steps else u_grid
    n = len(u_grid)
    # v[n] = a^n v0 + (1-a) * sum_{m<n} a^(n-1-m) u_d[m]  ->  causal convolution with a^k
    kernel = (1 - a) * a ** np.arange(min(n, int(8 * tau / H) + 1))
    forced = np.convolve(u_d, kernel)[:n]
    forced = np.concatenate([[0.0], forced[:-1]])                       # sum runs over m < n
    free = v0 * a ** np.arange(n)
    return free[frames], forced[frames]


def fit(trials, names, taus, delays, axis):
    """Grid search over (tau, D); g by least squares. Returns table of train RMS."""
    best = None
    for tau in taus:
        for D in delays:
            F, R = [], []
            for name in names:
                for seg in trials[name]:
                    u_grid, frames = to_grid(seg)
                    free, forced = simulate_parts(u_grid[:, axis], frames, seg["v"][0, axis], tau, int(round(D / H)))
                    F.append(forced)
                    R.append(seg["v"][:, axis] - free)
            F, R = np.concatenate(F), np.concatenate(R)
            g = float(F @ R / (F @ F))
            rms = float(np.sqrt(np.mean((R - g * F) ** 2)))
            if best is None or rms < best[0]:
                best = (rms, tau, D, g)
    return best


def score(trials, names, tau, D, g, axis):
    err, base = [], []
    for name in names:
        for seg in trials[name]:
            u_grid, frames = to_grid(seg)
            free, forced = simulate_parts(u_grid[:, axis], frames, seg["v"][0, axis], tau, int(round(D / H)))
            err.append(seg["v"][:, axis] - (free + g * forced))
            base.append(seg["v"][:, axis] - seg["u"][:, axis])              # "velocity = command" baseline
    err, base = np.concatenate(err), np.concatenate(base)
    return float(np.sqrt(np.mean(err ** 2))), float(np.sqrt(np.mean(base ** 2)))


if __name__ == "__main__":
    taus = np.geomspace(0.02, 1.0, 40)
    delays = np.arange(0, 0.405, 0.01)
    for rotate in (False, True):
        trials = load_segments(rotate)
        names = sorted(trials)
        val = names[::5]                                                     # every 5th trial held out
        train = [n for n in names if n not in val]
        print(f"\n=== commands {'rotated by yaw into world frame' if rotate else 'used as logged'}; "
              f"{len(train)} train / {len(val)} held-out trials ===")
        for axis, label in ((0, "vx (forward)"), (1, "vy (lateral)")):
            rms, tau, D, g = fit(trials, train, taus, delays, axis)
            v_rms, v_base = score(trials, val, tau, D, g, axis)
            print(f"{label}: tau = {tau:.3f} s, delay = {D:.2f} s, gain = {g:.3f} | "
                  f"train RMS {rms:.4f} m/s | held-out RMS {v_rms:.4f} m/s "
                  f"(baseline 'v = command': {v_base:.4f})")
