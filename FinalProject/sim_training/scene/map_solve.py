"""Offline pole map of a recorded flight: solve every pole's position once, from all frames.

The live tracker runs forward only, assumes a level camera and treats the lowest blue pixel as the
floor. Offline we can do better:
  - each frame's rays are turned by the LOGGED roll and pitch (the camera tilts 3-5 deg when the
    drone accelerates) and start at the logged height;
  - every pole sighting gives a precise bearing and a rough range; sightings from the whole flight
    are clustered, then each pole is placed by least squares over all its sightings (bearings
    weighted far more than ranges), which triangulates as the drone flies past.

    python -m sim_training.scene.map_solve trial_50 trial_85        # prints poles + fit residuals
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pole_map import track_positions  # noqa: E402
from sim_calibration import camera_rays, rot_x, rot_y, rot_z  # noqa: E402

CAL = json.loads((ROOT / "sim_calibration" / "calibration.json").read_text(encoding="utf-8"))["camera"]
SCENE = json.loads((Path(__file__).resolve().parent / "scene.json").read_text(encoding="utf-8"))
CROP = 110
CAM_OFFSET = np.array(SCENE["camera_offset_m"])
SIGMA_BEARING = np.radians(2.0)


def ray(u, v):
    r = camera_rays(np.asarray(u, float), np.asarray(v, float), CAL["f"], CAL["k1"], CAL["cy"])
    return r @ rot_y(np.radians(CAL["mount_tilt_deg"])).T


def attitude(state):
    """Body-to-world rotation from logged yaw, pitch and roll (degrees). Logged pitch is negative
    when the nose goes down, logged roll is negative when the left side goes down."""
    return (rot_z(np.radians(state.get("yaw", 0.0))) @ rot_y(np.radians(-state.get("pitch", 0.0)))
            @ rot_x(np.radians(state.get("roll", 0.0))))


def mask_at_crop(mask, crop_top):
    """Recorded masks start at their own crop row; return rows from CROP on."""
    return mask[CROP - crop_top:]


def sightings(mask, min_area=120):
    """Poles in a crop-110 mask: base column, base row (raw frame), clipped/edge flags, angular width
    rays. Blobs split by the prop guards are joined by column overlap (as safety_filter.detect)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    h, W = mask.shape
    parts = [k for k in range(1, n) if st[k][4] >= min_area // 3]
    group = {k: k for k in parts}

    def root(k):
        while group[k] != k:
            k = group[k]
        return k
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            ov = min(st[a][0] + st[a][2], st[b][0] + st[b][2]) - max(st[a][0], st[b][0])
            if ov >= 0.5 * min(st[a][2], st[b][2]):
                group[root(b)] = root(a)
    poles = {}
    for k in parts:
        poles.setdefault(root(k), []).append(k)
    out = []
    for ks in poles.values():
        x0 = min(st[k][0] for k in ks); x1 = max(st[k][0] + st[k][2] for k in ks)
        y0 = min(st[k][1] for k in ks); y1 = max(st[k][1] + st[k][3] for k in ks)
        area = sum(st[k][4] for k in ks)
        if area < min_area or (y1 - y0) < 0.25 * h or (y1 - y0) < 1.3 * (x1 - x0):
            continue
        low = max(ks, key=lambda k: st[k][1] + st[k][3])
        bottom = st[low][1] + st[low][3] - 1
        band = lab[max(bottom - 6, 0):bottom + 1, st[low][0]:st[low][0] + st[low][2]] == low
        uc = np.nonzero(band.any(0))[0].mean() + st[low][0]
        tall = max(ks, key=lambda k: st[k][3])
        mid = st[tall][1] + st[tall][3] // 2
        seg = np.nonzero(lab[mid, st[tall][0]:st[tall][0] + st[tall][2]] == tall)[0] + st[tall][0]
        out.append(dict(u=float(uc) + 0.5, v=float(bottom) + CROP + 0.5, clipped=bottom >= h - 3,
                        edge=x0 <= 1 or x1 >= W - 1,
                        width=(float(seg.min()), float(seg.max()) + 1.0, float(mid) + CROP + 0.5) if len(seg) >= 2 else None))
    return out


def observe(s, cam, R, blue_bottom, radius):
    """World bearing, floor range and width range of one sighting from camera position cam."""
    d = R @ ray(s["u"], s["v"])
    bearing = np.arctan2(d[1], d[0])
    r_floor = np.inf
    if d[2] < -1e-3 and not s["clipped"]:
        t = (cam[2] - blue_bottom) / -d[2]
        r_floor = np.hypot(t * d[0], t * d[1])
    r_width = np.inf
    if s["width"] is not None and not s["edge"]:
        a, b = (R @ ray(s["width"][0], s["width"][2]), R @ ray(s["width"][1], s["width"][2]))
        ang = np.arccos(np.clip(a @ b, -1, 1))
        r_width = radius / max(np.sin(ang / 2), 1e-3)
    return bearing, r_floor, r_width


def load_flight(trial_dir):
    d = Path(trial_dir)
    log = json.loads((d / "data_log.json").read_text())
    meta = json.loads((d / "metadata.json").read_text())
    xs, ys = track_positions(log)
    yaw0 = log[0]["state"].get("yaw", 0.0) if abs(log[0]["state"].get("yaw", 0.0)) >= 45 else 0.0
    frames = []
    for i, e in enumerate(log):
        m = cv2.imread(str(d / "masks" / f"{Path(e['image_path']).stem}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        st = dict(e["state"]); st["yaw"] = st.get("yaw", 0.0) - yaw0
        frames.append(dict(i=i, x=float(xs[i]), y=float(ys[i]), z=float(st["z"]), state=st,
                           mask=mask_at_crop(m, meta["crop_top"]), image=e["image_path"]))
    return frames, meta


def solve(frames, blue_bottom=None, radius=None, max_range=2.2, cluster_r=0.15, min_views=6):
    blue_bottom = SCENE["blue_bottom_m"] if blue_bottom is None else blue_bottom
    radius = SCENE["pole_radius_m"] if radius is None else radius
    obs = []
    for f in frames:
        if (f["mask"] > 0).mean() > 0.35:            # colour-corrupted frame
            continue
        R = attitude(f["state"])
        cam = np.array([f["x"], f["y"], f["z"]]) + R @ CAM_OFFSET
        for s in sightings(f["mask"]):
            b, rf, rw = observe(s, cam, R, blue_bottom, radius)
            r = min(rf, rw)
            if np.isfinite(r) and r < max_range:
                obs.append(dict(frame=f["i"], cam=cam[:2], bearing=b, r=r, rf=rf, rw=rw, s=s, R=R, z=cam[2]))
    if not obs:
        return [], obs
    pts = np.array([o["cam"] + o["r"] * np.array([np.cos(o["bearing"]), np.sin(o["bearing"])]) for o in obs])
    # greedy mean-shift clustering of the rough positions, near sightings first (better ranges)
    order = np.argsort([o["r"] for o in obs])
    centres, members = [], []
    for k in order:
        p = pts[k]
        if centres:
            dist = np.linalg.norm(np.array(centres) - p, axis=1)
            j = int(dist.argmin())
            if dist[j] < cluster_r:
                members[j].append(k)
                centres[j] = pts[members[j]].mean(0)
                continue
        centres.append(p.copy()); members.append([k])
    poles = []
    for c, mem in zip(centres, members):
        if len({obs[k]["frame"] for k in mem}) < min_views:
            continue
        poles.append(refine(c, [obs[k] for k in mem]))
    # re-associate every sighting to the solved poles by bearing, then refine once more
    for _ in range(2):
        groups = [[] for _ in poles]
        for o in obs:
            best, bj = np.radians(5.0), None
            for j, p in enumerate(poles):
                dvec = p["p"] - o["cam"]
                db = abs((np.arctan2(dvec[1], dvec[0]) - o["bearing"] + np.pi) % (2 * np.pi) - np.pi)
                rng = np.linalg.norm(dvec)
                if db < best and 0.6 * rng < o["r"] < 1.6 * rng:
                    best, bj = db, j
            if bj is not None:
                groups[bj].append(o)
        poles = [refine(p["p"], g) for p, g in zip(poles, groups) if len({o["frame"] for o in g}) >= min_views]
        poles = merge_close(poles)
    return poles, obs


RANGE_SIGMA = (0.05, 0.25)      # weak range prior: bearings place the poles, ranges only break ties


def refine(p0, group, iters=10):
    """Least squares over bearings (2 deg) and a weak range prior (sigma growing with range)."""
    p = np.array(p0, float)
    for _ in range(iters):
        H, r = [], []
        for o in group:
            dv = p - o["cam"]; rng = max(np.linalg.norm(dv), 1e-3)
            pred_b = np.arctan2(dv[1], dv[0])
            e_b = (o["bearing"] - pred_b + np.pi) % (2 * np.pi) - np.pi
            jb = np.array([-dv[1], dv[0]]) / rng ** 2
            H.append(jb / SIGMA_BEARING); r.append(e_b / SIGMA_BEARING)
            sr = RANGE_SIGMA[0] + RANGE_SIGMA[1] * o["r"]
            H.append(dv / rng / sr); r.append((o["r"] - rng) / sr)
        H, r = np.array(H), np.array(r)
        step = np.linalg.lstsq(H, r, rcond=None)[0]
        p = p + step
        if np.linalg.norm(step) < 1e-4:
            break
    res_b = [np.degrees((o["bearing"] - np.arctan2(*(p - o["cam"])[::-1]) + np.pi) % (2 * np.pi) - np.pi) for o in group]
    return dict(p=p, views=len({o["frame"] for o in group}), n=len(group),
                bearing_rms_deg=float(np.sqrt(np.mean(np.square(res_b)))), obs=group)


def merge_close(poles, d=0.17):
    """Two solved poles closer than d are one pole seen at two biased ranges: pool their sightings."""
    poles = sorted(poles, key=lambda q: -q["views"])
    out = []
    for p in poles:
        for k, q in enumerate(out):
            if np.linalg.norm(p["p"] - q["p"]) < d:
                out[k] = refine((q["p"] * q["views"] + p["p"] * p["views"]) / (q["views"] + p["views"]), q["obs"] + p["obs"])
                break
        else:
            out.append(p)
    return out


def range_scale(poles):
    """Median of (solved range / floor range) over all sightings: how the floor ranges are biased."""
    ratios = [np.linalg.norm(p["p"] - o["cam"]) / o["rf"] for p in poles for o in p["obs"] if np.isfinite(o["rf"])]
    return float(np.median(ratios)) if ratios else 1.0


def solve_scaled(frames, blue_bottom=None, radius=None, iters=3):
    """Solve, then correct the flow deck's distance scale so that triangulated ranges agree with the
    floor ranges: true displacement = logged / k. Frames are rescaled in place; returns poles, obs, k."""
    k_total = 1.0
    for _ in range(iters):
        poles, obs = solve(frames, blue_bottom, radius)
        k = range_scale(poles)
        if abs(k - 1) < 0.01:
            break
        for f in frames:
            f["x"] /= k
            f["y"] /= k
        k_total *= k
    return poles, obs, k_total


if __name__ == "__main__":
    for name in sys.argv[1:]:
        frames, meta = load_flight(ROOT / "il_dataset" / name)
        poles, obs = solve(frames)
        print(name, f"{len(obs)} sightings -> {len(poles)} poles")
        for p in sorted(poles, key=lambda q: q["p"][0]):
            print(f"   ({p['p'][0]:.2f}, {p['p'][1]:+.2f})  views {p['views']:3d}  bearing rms {p['bearing_rms_deg']:.1f} deg")
