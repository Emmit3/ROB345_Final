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
    """Poles in a crop-space mask (rows start at CROP_TOP of the raw frame) -> list of (fwd, left, info)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    h = mask.shape[0]
    out = []
    for k in range(1, n):
        x0, y0, w, hh, area = stats[k]
        if area < min_area or hh < 12:
            continue
        # poles are tall and narrow at every range; analog colour glitches (orange end wall, magenta
        # tint) give wide, short blobs
        if hh < 0.25 * h or hh < 1.3 * w:
            continue
        rows = np.nonzero((lab[y0:y0 + hh, x0:x0 + w] == k).any(1))[0] + y0
        bottom = rows.max()
        band = lab[max(bottom - 6, y0):bottom + 1, x0:x0 + w] == k        # columns at the base
        cols = np.nonzero(band.any(0))[0] + x0
        uc = cols.mean()
        v_raw = bottom + CROP_TOP + 0.5
        clipped = bottom >= h - 3
        # floor range from the base
        ray = rays(uc, v_raw)
        d_floor = np.inf
        if ray[2] < -1e-3 and not clipped:
            t = z / -ray[2]
            d_floor = np.hypot(t * ray[0], t * ray[1])
        # width range at the middle of the visible pole (poles bend a little, so use a short band)
        mid = (y0 + bottom) // 2
        seg = np.nonzero(lab[mid] == k)[0]
        if len(seg) < 2:
            continue
        a, b = rays([seg.min(), seg.max() + 1.0], [mid + CROP_TOP + .5] * 2)
        ang = np.arccos(np.clip(a @ b, -1, 1))
        d_width = POLE_RADIUS / max(np.sin(ang / 2), 1e-3)
        d = min(d_floor, d_width)
        bearing = np.arctan2(ray[1], ray[0])          # + left
        out.append((d * np.cos(bearing), d * np.sin(bearing),
                    dict(d_floor=float(d_floor), d_width=float(d_width), u=float(uc), clipped=bool(clipped))))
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


class CBF:
    def __init__(self, clearance=0.15, alpha=1.0, vmax=0.2, lookahead=0.2):
        self.D = POLE_RADIUS + GUARD_RADIUS + clearance
        self.alpha, self.vmax, self.lookahead = alpha, vmax, lookahead
        vx, vy = np.meshgrid(np.linspace(0, vmax, 21), np.linspace(-vmax, vmax, 41))
        self.grid = np.stack([vx.ravel(), vy.ravel()], 1)

    def filter(self, u_ref, pos, poles, vel=(0.0, 0.0)):
        """u_ref (vx, vy) world-frame command; pos drone (x, y); poles list of (x, y). -> (u, info)."""
        u_ref = np.asarray(u_ref, float)
        if not len(poles):
            return u_ref, dict(active=False, h_min=np.inf)
        # predict where the drone will be when this command takes effect (velocity loop lag + delay)
        p = np.asarray(pos, float) + self.lookahead * np.asarray(vel, float)
        r = np.asarray(poles, float) - p                     # (n, 2)
        h = (r ** 2).sum(1) - self.D ** 2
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
    """Wrap any plan_frame policy (PoleFlowPolicy, RulePolicy) with the pole map + CBF."""

    def __init__(self, policy, color="red", clearance=0.15, alpha=1.0):
        from augmentation.augment import pole_mask_hsv
        self.policy, self.color, self.mask_fn = policy, color, pole_mask_hsv
        self.map, self.cbf = PoleMap(), CBF(clearance=clearance, alpha=alpha)
        self.stats = getattr(policy, "stats", {"crop_top": CROP_TOP})
        self.x = self.y = 0.0
        self.vel = np.zeros(2)
        self.last = None
        self.interventions = self.frames = 0

    def reset(self, *a, **k):
        self.policy.reset(*a, **k)
        self.map.reset()
        self.x = self.y = 0.0
        self.vel = np.zeros(2)
        self.last = None

    def observe_state(self, x, y):
        self.x, self.y = float(x), float(y)
        self.policy.observe_state(x, y)

    def plan_frame(self, frame_bgr, *a, **k):
        cmd = np.array(self.policy.plan_frame(frame_bgr, *a, **k), np.float32)
        crop = frame_bgr[CROP_TOP:] if frame_bgr.shape[0] == FRAME_H else frame_bgr
        self.map.update(self.mask_fn(crop, self.color), self.x, self.y)
        u, info = self.cbf.filter(cmd[0, :2], (self.x, self.y), self.map.confirmed(), self.vel)
        self.vel = np.asarray(u, float)
        self.frames += 1
        self.interventions += int(info["active"])
        self.last = dict(info, poles=[[round(float(v), 2) for v in p] for p in self.map.confirmed()],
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
