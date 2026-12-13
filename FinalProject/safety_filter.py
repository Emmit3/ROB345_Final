"""CBF safety filter: keep a minimum clearance from every pole, including poles that have left the view.

1. Detect poles in the pole-colour mask and place each on the floor with the calibrated fisheye camera
   (ray through the pole's lowest pixel hits the floor; a width-based range is the cross-check and the
   closer of the two is used, so occluded or clipped bases err on the safe side).
2. Remember them in the world frame (flow-deck x, y). A pole must be seen twice before it counts, so a
   single corrupted analog frame cannot invent one.
3. Control barrier function for each remembered pole i, with r_i = p_i - p_drone:
       h_i = |r_i|^2 - D^2          D = pole radius + guard radius + clearance
       h_i' = -2 r_i . u >= -alpha h_i    (single integrator, u = commanded velocity)
   and pick the command nearest the policy's that satisfies every constraint and the speed box.
   If no command does (already inside D), fly the one that best opens the distance.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from sim_calibration import FRAME_H, FRAME_W, camera_rays, rot_y

CAL = json.loads((Path(__file__).resolve().parent / "sim_calibration" / "calibration.json").read_text())["camera"]
CROP_TOP = 110
POLE_RADIUS = 0.053        # calibrated from 978 real demo sightings (`python safety_filter.py radius`)
GUARD_RADIUS = 0.12        # Crazyflie Brushless with prop guards, centre to guard edge
CAM_HEIGHT = 0.5           # fallback when no z estimate


def rays(u, v):
    """Unit rays (x forward, y left, z up) in the level body frame for raw-frame pixel coordinates."""
    r = camera_rays(np.asarray(u, float), np.asarray(v, float), CAL["f"], CAL["k1"], CAL["cy"])
    return r @ rot_y(np.radians(CAL["mount_tilt_deg"])).T


def detect(mask, z=CAM_HEIGHT, min_area=120):
    """Poles in a crop-space mask (rows start at CROP_TOP of the raw frame) -> list of (fwd, left, info).

    The prop guards cross the image, so one pole often shows as two or three blobs stacked in the same
    columns. Blobs whose column spans mostly overlap are joined into one pole first: its base is the
    lowest blob's, its width is measured on the tallest (least occluded) blob."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    h, W = mask.shape
    parts = [k for k in range(1, n) if stats[k][4] >= min_area // 3]
    group = {k: k for k in parts}

    def root(k):
        while group[k] != k:
            k = group[k]
        return k
    for i, a in enumerate(parts):
        ax0, ay0, aw, ah = stats[a][:4]
        for b in parts[i + 1:]:
            bx0, by0, bw, bh = stats[b][:4]
            overlap = min(ax0 + aw, bx0 + bw) - max(ax0, bx0)
            if overlap >= 0.5 * min(aw, bw):
                group[root(b)] = root(a)
    poles = {}
    for k in parts:
        poles.setdefault(root(k), []).append(k)
    out = []
    for ks in poles.values():
        x0 = min(stats[k][0] for k in ks)
        x1 = max(stats[k][0] + stats[k][2] for k in ks)
        y0 = min(stats[k][1] for k in ks)
        y1 = max(stats[k][1] + stats[k][3] for k in ks)
        area = sum(stats[k][4] for k in ks)
        span, w = y1 - y0, x1 - x0
        if area < min_area or span < 0.25 * h or span < 1.3 * w:
            continue       # analog colour glitches (orange end wall, magenta tint) are wide, short blobs
        low = max(ks, key=lambda k: stats[k][1] + stats[k][3])
        tall = max(ks, key=lambda k: stats[k][3])
        bottom = stats[low][1] + stats[low][3] - 1
        lx0, lw = stats[low][0], stats[low][2]
        band = lab[max(bottom - 6, 0):bottom + 1, lx0:lx0 + lw] == low       # columns at the base
        cols = np.nonzero(band.any(0))[0] + lx0
        uc = cols.mean()
        v_raw = bottom + CROP_TOP + 0.5
        clipped = bottom >= h - 3
        ray = rays(uc, v_raw)
        d_floor = np.inf
        if ray[2] < -1e-3 and not clipped:
            t = z / -ray[2]
            d_floor = np.hypot(t * ray[0], t * ray[1])
        tx0, ty0, tw, th = stats[tall][:4]
        mid = ty0 + th // 2
        seg = np.nonzero(lab[mid, tx0:tx0 + tw] == tall)[0] + tx0
        d_width = np.inf
        edge = x0 <= 1 or x1 >= W - 1
        if len(seg) >= 2 and not edge:     # a pole cut by the image edge has no meaningful width
            a, b = rays([seg.min(), seg.max() + 1.0], [mid + CROP_TOP + .5] * 2)
            ang = np.arccos(np.clip(a @ b, -1, 1))
            d_width = POLE_RADIUS / max(np.sin(ang / 2), 1e-3)
        d = min(d_floor, d_width)
        if not np.isfinite(d):
            continue
        bearing = np.arctan2(ray[1], ray[0])          # + left
        out.append((d * np.cos(bearing), d * np.sin(bearing),
                    dict(d_floor=float(d_floor), d_width=float(d_width), u=float(uc), clipped=bool(clipped),
                         edge=bool(edge), range=float(d), bearing=float(bearing), parts=len(ks))))
    return out


class PoleMap:
    """World-frame pole memory. Observations merge into the nearest track within `gate` metres."""

    def __init__(self, gate=0.3, confirm=2, forget_behind=0.8, max_range=2.5, glitch_fraction=0.35):
        self.gate, self.confirm, self.forget_behind = gate, confirm, forget_behind
        self.max_range, self.glitch_fraction = max_range, glitch_fraction
        self.reset()

    def reset(self):
        self.tracks = []          # dicts: p (2,), w, hits

    def update(self, mask, x, y, yaw=0.0, z=CAM_HEIGHT):
        if (mask > 0).mean() > self.glitch_fraction:       # colour-corrupted frame: trust nothing in it
            return []
        c, s = np.cos(yaw), np.sin(yaw)
        seen = []
        for fwd, left, info in detect(mask, z):
            d = np.hypot(fwd, left)
            if d > self.max_range:
                continue
            p = np.array([x + c * fwd - s * left, y + s * fwd + c * left])
            wt = 1.0 / max(d, 0.2) ** 2                    # near sightings are more accurate
            best = min(self.tracks, key=lambda t: np.linalg.norm(t["p"] - p), default=None)
            if best is not None and np.linalg.norm(best["p"] - p) < self.gate:
                best["p"] = (best["p"] * best["w"] + p * wt) / (best["w"] + wt)
                best["w"] = min(best["w"] + wt, 50.0)
                best["hits"] += 1
            else:
                self.tracks.append(dict(p=p, w=wt, hits=1))
            seen.append(p)
        self.tracks = [t for t in self.tracks if t["p"][0] > x - self.forget_behind]
        return seen

    def confirmed(self):
        return [t["p"] for t in self.tracks if t["hits"] >= self.confirm]


class PoleTracker:
    """Poles tracked the way the camera measures them: bearing is precise, range is not.

    Each sighting becomes a world-frame point with an ellipse stretched along the camera ray
    (sigma_range = RANGE_SIGMA0 + RANGE_SIGMA1 * range, sigma_bearing small). Each pole is a Kalman
    track (mean + 2x2 covariance); a sighting joins the track it is statistically closest to
    (Mahalanobis gate), so a pole seen at drifting range stays one pole. Tracks that become
    indistinguishable are merged. Sightings far away or at extreme angles (fisheye edges, walls,
    netting) are ignored, except very near ones, which matter most."""

    RANGE_SIGMA0, RANGE_SIGMA1 = 0.04, 0.07     # fitted to the real demo scatter (+-0.1 m at 0.6 m)
    BEARING_SIGMA = np.radians(3.0)
    ODOM_SIGMA_PER_STEP = 0.004                  # flow-deck drift added to every track each step

    def __init__(self, max_range=1.5, max_bearing_deg=55, near_any_angle=0.6, confirm=2,
                 forget_behind=0.8, gate_chi2=9.21, merge_chi2=4.0, glitch_fraction=0.35):
        self.max_range, self.max_bearing = max_range, np.radians(max_bearing_deg)
        self.near_any_angle, self.confirm, self.forget_behind = near_any_angle, confirm, forget_behind
        self.gate_chi2, self.merge_chi2, self.glitch_fraction = gate_chi2, merge_chi2, glitch_fraction
        self.reset()

    def reset(self):
        self.tracks = []          # dicts: p (2,), P (2, 2), hits

    def measurement(self, rng, bearing, x, y, yaw):
        a = yaw + bearing
        u = np.array([np.cos(a), np.sin(a)])              # along the ray
        n = np.array([-u[1], u[0]])                       # across it
        sr = self.RANGE_SIGMA0 + self.RANGE_SIGMA1 * rng
        sb = max(rng, 0.1) * self.BEARING_SIGMA
        R = sr ** 2 * np.outer(u, u) + sb ** 2 * np.outer(n, n)
        return np.array([x, y]) + rng * u, R

    def update(self, mask, x, y, yaw=0.0, z=CAM_HEIGHT):
        q = self.ODOM_SIGMA_PER_STEP ** 2 * np.eye(2)
        for t in self.tracks:
            t["P"] = t["P"] + q
        if (mask > 0).mean() > self.glitch_fraction:       # colour-corrupted frame: trust nothing in it
            return []
        seen = []
        for _, _, info in detect(mask, z):
            rng, b = info["range"], info["bearing"]
            if rng > self.max_range or (abs(b) > self.max_bearing and rng > self.near_any_angle):
                continue
            m, R = self.measurement(rng, b, x, y, yaw)
            best, best_d2 = None, self.gate_chi2
            for t in self.tracks:
                S = t["P"] + R
                e = m - t["p"]
                d2 = e @ np.linalg.solve(S, e)
                if d2 < best_d2:
                    best, best_d2 = t, d2
            if best is None:
                self.tracks.append(dict(p=m, P=R.copy(), hits=1))
            else:
                S = best["P"] + R
                K = best["P"] @ np.linalg.inv(S)
                best["p"] = best["p"] + K @ (m - best["p"])
                best["P"] = (np.eye(2) - K) @ best["P"]
                best["hits"] += 1
            seen.append(m)
        self._merge()
        self.tracks = [t for t in self.tracks if t["p"][0] > x - self.forget_behind]
        return seen

    def _merge(self):
        merged = True
        while merged:
            merged = False
            for i in range(len(self.tracks)):
                for j in range(i + 1, len(self.tracks)):
                    a, b = self.tracks[i], self.tracks[j]
                    e = a["p"] - b["p"]
                    if e @ np.linalg.solve(a["P"] + b["P"], e) < self.merge_chi2:
                        Pi = np.linalg.inv(a["P"]) + np.linalg.inv(b["P"])
                        P = np.linalg.inv(Pi)
                        a["p"] = P @ (np.linalg.solve(a["P"], a["p"]) + np.linalg.solve(b["P"], b["p"]))
                        a["P"], a["hits"] = P, a["hits"] + b["hits"]
                        del self.tracks[j]
                        merged = True
                        break
                if merged:
                    break

    def confirmed(self):
        return [t for t in self.tracks if t["hits"] >= self.confirm]


class CBF:
    def __init__(self, clearance=0.15, alpha=1.0, vmax=0.2, lookahead=0.2):
        self.D = POLE_RADIUS + GUARD_RADIUS + clearance
        self.alpha, self.vmax, self.lookahead = alpha, vmax, lookahead
        vx, vy = np.meshgrid(np.linspace(0, vmax, 21), np.linspace(-vmax, vmax, 41))
        self.grid = np.stack([vx.ravel(), vy.ravel()], 1)

    def filter(self, u_ref, pos, poles, vel=(0.0, 0.0), margins=None):
        """u_ref (vx, vy) world-frame command; pos drone (x, y); poles list of (x, y). -> (u, info)."""
        u_ref = np.asarray(u_ref, float)
        if not len(poles):
            return u_ref, dict(active=False, h_min=np.inf)
        # predict where the drone will be when this command takes effect (velocity loop lag + delay)
        p = np.asarray(pos, float) + self.lookahead * np.asarray(vel, float)
        r = np.asarray(poles, float) - p                     # (n, 2)
        D = self.D + (np.zeros(len(r)) if margins is None else np.asarray(margins, float))
        h = (r ** 2).sum(1) - D ** 2
        slack = -2 * self.grid @ r.T + self.alpha * h        # (grid, n), feasible where >= 0
        ok = (slack >= 0).all(1)
        ref_ok = (-2 * r @ u_ref + self.alpha * h >= 0).all()
        if ref_ok:
            return u_ref, dict(active=False, h_min=float(h.min()))
        if ok.any():
            cand = self.grid[ok]
        else:   # already inside the margin: among the commands that open it nearly as fast as possible,
                # keep the one nearest the policy's, so it does not flip to the other side of the pole
            worst = slack.min(1)
            cand = self.grid[worst >= worst.max() - 0.01]
        u = cand[np.argmin(((cand - u_ref) ** 2).sum(1))]
        return u, dict(active=True, h_min=float(h.min()), feasible=bool(ok.any()))


class SafePolicy:
    """Wrap any plan_frame policy (PoleFlowPolicy, RulePolicy) with the pole tracker + CBF.

    tracker="kf"     (default) bearing-precise Kalman tracks; each pole's safety radius grows by its
                     position uncertainty plus a drift margin; the drone's future position is
                     predicted from its MEASURED velocity over the command delay + lag (inertia).
    tracker="simple" the first version (nearest-point merging, commanded velocity), for comparison."""

    def __init__(self, policy, color="red", clearance=0.15, alpha=1.0, tracker="kf", lookahead=0.27,
                 drift_margin=0.02, sigma_k=1.0, rate=None):
        from augmentation.augment import pole_mask_hsv
        from pole_features import DEMO_RATE_HZ
        self.policy, self.color, self.mask_fn = policy, color, pole_mask_hsv
        self.kind = tracker
        self.map = PoleTracker() if tracker == "kf" else PoleMap()
        self.cbf = CBF(clearance=clearance, alpha=alpha, lookahead=lookahead if tracker == "kf" else 0.2)
        self.drift_margin, self.sigma_k = drift_margin, sigma_k
        self.dt = 1.0 / (rate or DEMO_RATE_HZ)
        self.stats = getattr(policy, "stats", {"crop_top": CROP_TOP})
        self.interventions = self.frames = 0
        self._clear()

    def _clear(self):
        self.x = self.y = 0.0
        self.prev = None
        self.vel = np.zeros(2)
        self.last = None

    def reset(self, *a, **k):
        self.policy.reset(*a, **k)
        self.map.reset()
        self._clear()

    def observe_state(self, x, y):
        self.x, self.y = float(x), float(y)
        self.policy.observe_state(x, y)

    def plan_frame(self, frame_bgr, *a, **k):
        cmd = np.array(self.policy.plan_frame(frame_bgr, *a, **k), np.float32)
        crop = frame_bgr[CROP_TOP:] if frame_bgr.shape[0] == FRAME_H else frame_bgr
        self.map.update(self.mask_fn(crop, self.color), self.x, self.y)
        pos = np.array([self.x, self.y])
        if self.kind == "kf":
            if self.prev is not None:          # measured velocity, lightly smoothed against estimator noise
                self.vel = 0.5 * self.vel + 0.5 * (pos - self.prev) / self.dt
            self.prev = pos
            tracks = self.map.confirmed()
            poles = [t["p"] for t in tracks]
            margins = [self.drift_margin + self.sigma_k * float(np.sqrt(np.linalg.eigvalsh(t["P"])[-1]))
                       for t in tracks]
            u, info = self.cbf.filter(cmd[0, :2], pos, poles, self.vel, margins)
        else:
            poles, margins = self.map.confirmed(), []
            u, info = self.cbf.filter(cmd[0, :2], pos, poles, self.vel)
            self.vel = np.asarray(u, float)
        self.frames += 1
        self.interventions += int(info["active"])
        self.last = dict(info, poles=[[round(float(v), 2) for v in p] for p in poles],
                         margins=[round(m, 3) for m in margins],
                         ref=[round(float(v), 3) for v in cmd[0, :2]], out=[round(float(v), 3) for v in u])
        cmd[0, :2] = u
        return cmd


def calibrate_radius(trials=range(92, 105), data="il_dataset"):
    """Pole radius from far, unclipped poles: r = d_floor * sin(angular width / 2)."""
    global POLE_RADIUS
    est = []
    for t in trials:
        d = Path(data) / f"trial_{t:02d}"
        log = json.loads((d / "data_log.json").read_text())
        for e in log[::5]:
            m = cv2.imread(str(d / "masks" / Path(e["image_path"]).with_suffix(".png").name), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            POLE_RADIUS = 1.0                      # makes d_width = 1/sin(ang/2)
            for _, _, info in detect(m, e["state"]["z"]):
                if 0.6 < info["d_floor"] < 1.8 and not info["clipped"]:
                    est.append(info["d_floor"] / info["d_width"])
    est = np.array(est)
    print(f"{len(est)} sightings: pole radius median {np.median(est):.3f} m (p25 {np.percentile(est, 25):.3f}, "
          f"p75 {np.percentile(est, 75):.3f})")


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["radius"]:
        calibrate_radius()
