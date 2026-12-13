"""
rule_policy.py - hand-written slalom controller on the pole mask, as a baseline, teacher and guard.

Inputs each frame: the camera frame (-> HSV pole mask -> 16-strip profile, see pole_features.py)
and the drone's lateral position y (metres, + = left, 0 = the start/goal centre line).

The rule (the same one the demo checker and the recorder guide use):
  1. Always fly forward at `vx`.
  2. A pole "blocks" when it reaches the centre strips and its base is at least `decide_base`
     (0.85 = the pilot's median dodge start, about 0.65 m away in the calibrated sim).
  3. Dodge to the side with more free strips beside that pole (free = no other near pole).
  4. Tie (|left - right| <= 1 strip): go toward the centre line; exactly on it, go left.
  5. Commit: keep the side until no near pole (base >= `near_base`) is left in the hold strips.
  6. Otherwise steer back toward y = 0 (unless a near pole sits on the side we'd move toward).
Crazyflie convention: +vy = LEFT. Left in the image = strip 0.

Sim:
    python rule_policy.py sim --layout center slalom mirrored --episodes 3 --results runs/rule/sim.json
"""
import argparse
import math
from pathlib import Path

import numpy as np

from pole_features import BINS, DEMO_RATE_HZ, mask_features

CROP_TOP = 110          # the recorder keeps rows 110..479 of the raw 640x480 frame


def near_runs(cov, base, near_base):
    """Contiguous strips holding a near pole: list of (start, end_inclusive, max_base)."""
    occ = (cov > 0) & (base >= near_base)
    runs, i = [], 0
    while i < len(occ):
        if occ[i]:
            j = i
            while j + 1 < len(occ) and occ[j + 1]:
                j += 1
            runs.append((i, j, float(base[i:j + 1].max())))
            i = j + 1
        else:
            i += 1
    return runs


def choose_side(runs, blocking, y, tie_strips=1, centre_band=0.10):
    """+1 = left, -1 = right, for the blocking run (start, end, base)."""
    start, end, _ = blocking
    left_wall = max([e for s, e, _ in runs if e < start], default=-1)
    right_wall = min([s for s, e, _ in runs if s > end], default=BINS)
    free_left, free_right = start - left_wall - 1, right_wall - end - 1
    if abs(free_left - free_right) > tie_strips:
        return (1 if free_left > free_right else -1), free_left, free_right
    if y > centre_band:
        return -1, free_left, free_right      # left of the centre line -> go right
    if y < -centre_band:
        return 1, free_left, free_right
    return 1, free_left, free_right            # fixed tie-break: left


class RulePolicy:
    def __init__(self, color="blue", vx=0.2, vy=0.2, decide_base=0.85, near_base=0.6,
                 centre=(5, 10), hold=(4, 11), centre_band=0.10, settle_band=0.05, min_hold_s=0.3,
                 rate=None):
        self.color, self.vx, self.vy = color, vx, vy
        self.decide_base, self.near_base = decide_base, near_base
        self.centre, self.hold = centre, hold
        self.centre_band, self.settle_band = centre_band, settle_band
        self.min_hold = int(round(min_hold_s * (rate or DEMO_RATE_HZ)))
        self.stats = {"crop_top": CROP_TOP}
        self.reset()

    def reset(self, seed=None):
        self.side = None          # committed dodge side, +1 left / -1 right
        self.held = 0
        self.returning = False
        self.y = 0.0
        self.last = {}

    def observe_state(self, x, y):
        self.y = float(y)

    def features(self, frame_bgr):
        from augmentation.augment import pole_mask_hsv
        crop = frame_bgr[CROP_TOP:] if frame_bgr.shape[0] == 480 else frame_bgr
        return mask_features(pole_mask_hsv(crop, self.color))

    def decide(self, feats, y):
        cov, base = feats[:BINS], feats[BINS:]
        runs = near_runs(cov, base, self.near_base)
        c0, c1 = self.centre
        h0, h1 = self.hold
        in_zone = lambda r, a, b: r[0] <= b and r[1] >= a
        info = {"runs": runs}
        if self.side is not None:
            self.held += 1
            still = any(in_zone(r, h0, h1) for r in runs)
            if still or self.held < self.min_hold:
                return self.side * self.vy, dict(info, mode="commit")
            self.side = None
        blocking = [r for r in runs if in_zone(r, c0, c1) and r[2] >= self.decide_base]
        if blocking:
            target = max(blocking, key=lambda r: r[2])
            self.side, fl, fr = choose_side(runs, target, y, centre_band=self.centre_band)
            self.held = 0
            return self.side * self.vy, dict(info, mode="dodge", free_left=fl, free_right=fr)
        # return to the centre line, with hysteresis
        if abs(y) > self.centre_band:
            self.returning = True
        elif abs(y) < self.settle_band:
            self.returning = False
        if self.returning:
            direction = -1 if y > 0 else 1
            toward = range(0, BINS // 2) if direction > 0 else range(BINS // 2, BINS)
            if any(r[0] in toward or r[1] in toward for r in runs):
                return 0.0, dict(info, mode="hold-off")   # a near pole on that side: wait
            return direction * self.vy, dict(info, mode="return")
        return 0.0, dict(info, mode="straight")

    def plan_frame(self, frame_bgr, generator=None, noise=None):
        vy, self.last = self.decide(self.features(frame_bgr), self.y)
        return np.array([[self.vx, vy, 0.0, 0.0]], np.float32)


def main(argv=None):
    from simulation import LAYOUTS, run_simulation
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    sim = sub.add_parser("sim", help="fly the rule in the MuJoCo course")
    sim.add_argument("--layout", nargs="+", choices=LAYOUTS, default=list(LAYOUTS))
    sim.add_argument("--episodes", type=int, default=3)
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--realism", choices=("nominal", "calibrated"), default="calibrated")
    sim.add_argument("--appearance", default="nominal")
    sim.add_argument("--calibration", type=Path, default=Path(__file__).resolve().parent / "sim_calibration")
    sim.add_argument("--color", default="blue", help="pole colour preset for the mask (sim poles are blue)")
    sim.add_argument("--decide-base", type=float, default=0.85)
    sim.add_argument("--vx", type=float, default=0.2)
    sim.add_argument("--seconds", type=float, default=25)
    sim.add_argument("--land-after-m", type=float, default=3.05)
    sim.add_argument("--video", action="store_true")
    sim.add_argument("--video-dir", type=Path)
    sim.add_argument("--results", type=Path)
    args = parser.parse_args(argv)
    if not math.isfinite(args.decide_base):
        parser.error("--decide-base must be finite")
    args.checkpoint = Path(f"rule_policy/rule-decide{args.decide_base:g}.pt")   # only names sim videos
    policy = RulePolicy(color=args.color, vx=args.vx, decide_base=args.decide_base)
    run_simulation(args, policy)


if __name__ == "__main__":
    main()
