"""Fit the MuJoCo course to the real flights, and render camera frames that look like the receiver's.

    python sim_calibration.py fit                    # writes sim_calibration/ from il_dataset trials 1-68
    python sim_calibration.py fit --skip-camera      # refit everything except the slow geometry search
    python sim_calibration.py compare                # side-by-side real vs nominal vs calibrated frames
    python sim_calibration.py gap --checkpoint checkpoints/flow-dinov2/best.pt   # measure the remaining gap

Everything is measured from il_dataset:

- dynamics: commanded -> estimated body velocity (gain, first-order lag, dead time, residual noise),
  fitted on the continuous 20 Hz team flights (trials 39-68);
- attitude: the camera tilts with acceleration (pitch/roll degrees per m/s^2);
- camera: a fisheye lens (focal length, cubic distortion, principal row), the mount's down tilt,
  the turf strip's width and centre, and the end wall distance. These are fitted by ray-casting
  the room from each frame's logged pose and matching turf / end wall / white pixels in the
  real frame (pole masks and the prop guards are ignored);
- prop guards: a per-trial median of the static, dark, unsaturated pixels, kept as RGBA templates;
- surface colours: real medians for turf, walls, end wall and poles (via the SAM pole masks);
- image noise: temporal spread of the static guard pixels.

`CalibratedCamera` uses the result in simulation.py: it renders a wide pinhole view, remaps it to
the fitted fisheye with the attitude tilt, composites a real guard template and adds the noise.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from dataloader import DEFAULT_DATA_DIR

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "sim_calibration"
CLEAN_TRIALS = range(1, 69)
CONTINUOUS_TRIALS = range(39, 69)      # team flights: no frames removed, steady 20 Hz
DT = 0.05
FRAME_W, FRAME_H = 640, 480


# ----------------------------------------------------------------------------- data

def trial_dir(data, t):
    return Path(data) / f"trial_{t:02d}"


def load_log(data, t):
    d = trial_dir(data, t)
    log = json.loads((d / "data_log.json").read_text(encoding="utf-8"))
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    return d, log, meta


def body_velocity(log):
    s = {k: np.array([e["state"][k] for e in log]) for k in ("vx", "vy", "yaw")}
    yaw = np.radians(s["yaw"])
    c, sn = np.cos(yaw), np.sin(yaw)
    return c * s["vx"] + sn * s["vy"], -sn * s["vx"] + c * s["vy"]


def full_frame(image, crop):
    """Put a recorded (top-cropped) image back in raw 640x480 coordinates; returns frame, valid rows mask."""
    frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    frame[crop:] = image
    return frame


# ----------------------------------------------------------------------------- dynamics

def first_order(u, gain, tau, delay, v0):
    alpha = 1 - np.exp(-DT / tau)
    ud = np.concatenate([np.full(delay, u[0]), u])[:len(u)] * gain
    v = np.empty_like(u)
    v[0] = v0
    for k in range(1, len(u)):
        v[k] = v[k - 1] + alpha * (ud[k - 1] - v[k - 1])
    return v


def fit_dynamics(data):
    segments = []
    for t in CONTINUOUS_TRIALS:
        _, log, _ = load_log(data, t)
        actions = np.array([e["action"] for e in log])
        vxb, vyb = body_velocity(log)
        segments.append((actions[:, 0], actions[:, 1], vxb, vyb))
    out = {}
    for name, ui, vi in (("forward", 0, 2), ("lateral", 1, 3)):
        best = None
        for gain in np.arange(.70, 1.101, .02):
            for tau in (.03, .05, .075, .1, .125, .15, .2, .25, .3):
                for delay in range(7):
                    err = np.concatenate([first_order(s[ui], gain, tau, delay, s[vi][0]) - s[vi] for s in segments])
                    rmse = float(np.sqrt(np.mean(err ** 2)))
                    if best is None or rmse < best[0]:
                        best = (rmse, float(gain), tau, delay, float(err.std()))
        out[name] = dict(gain=round(best[1], 3), tau_s=best[2], delay_steps=best[3],
                         rmse_mps=round(best[0], 4), residual_std_mps=round(best[4], 4))
        print(f"dynamics {name}: {out[name]}")
    return out


def fit_attitude(data):
    """Degrees of camera nose-down / left-down per m/s^2 of forward / left acceleration."""
    pitch, roll, ax, ay = [], [], [], []
    for t in CONTINUOUS_TRIALS:
        _, log, _ = load_log(data, t)
        vxb, vyb = body_velocity(log)
        pitch += [e["state"]["pitch"] for e in log]
        roll += [e["state"]["roll"] for e in log]
        ax += list(np.gradient(vxb, DT))
        ay += list(np.gradient(vyb, DT))
    pitch, roll, ax, ay = map(np.array, (pitch, roll, ax, ay))
    # Accelerating forward pitches the nose down and logs negative pitch; accelerating left
    # lowers the left side and logs negative roll. Store physical tilts.
    k_pitch = -float(np.polyfit(ax, pitch, 1)[0])
    k_roll = -float(np.polyfit(ay, roll, 1)[0])
    out = dict(nose_down_deg_per_mps2=round(k_pitch, 3), left_down_deg_per_mps2=round(k_roll, 3),
               corr_pitch=round(float(abs(np.corrcoef(ax, pitch)[0, 1])), 3),
               corr_roll=round(float(abs(np.corrcoef(ay, roll)[0, 1])), 3))
    print(f"attitude: {out}")
    return out


def fit_camera_latency(data, trials=CONTINUOUS_TRIALS, max_lag=6):
    """Frames by which image motion lags the estimator's lateral velocity (cross-correlation peak)."""
    curves = []
    for t in trials:
        d, log, _ = load_log(data, t)
        _, vyb = body_velocity(log)
        prev, flow = None, []
        for e in log:
            g = cv2.cvtColor(cv2.imread(str(d / e["image_path"])), cv2.COLOR_BGR2GRAY)[150:260, 200:440]
            g = g.astype(np.float32)
            flow.append(cv2.phaseCorrelate(prev, g)[0][0] if prev is not None else 0.)
            prev = g
        flow = np.array(flow) - np.mean(flow)
        v = vyb - vyb.mean()
        n = len(v)
        curves.append([abs(np.corrcoef(flow[max_lag + k:n - max_lag + k], v[max_lag:n - max_lag])[0, 1])
                       for k in range(-max_lag, max_lag + 1)])
    curve = np.nanmean(np.array(curves), 0)
    lag = int(np.argmax(curve)) - max_lag
    out = dict(image_lag_steps=max(lag, 0), correlation_by_lag=[round(float(c), 3) for c in curve])
    print(f"camera latency: {lag} frames behind the estimator")
    return out


# ----------------------------------------------------------------------------- camera geometry

def rot_y(a):   # positive a: nose (+x) down
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(b):   # positive b: left (+y) side up
    c, s = np.cos(b), np.sin(b)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(y):
    c, s = np.cos(y), np.sin(y)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fisheye_theta(r, f, k1):
    """Angle from the optical axis for image radius r under r = f (theta + k1 theta^3)."""
    th = r / f
    for _ in range(10):
        th = th - (th + k1 * th ** 3 - r / f) / (1 + 3 * k1 * th ** 2)
    return th


def camera_rays(u, v, f, k1, cy, cx=FRAME_W / 2):
    """Unit rays in the camera body frame (x forward, y left, z up) for pixel coordinates."""
    du, dv = u - cx, v - cy
    r = np.hypot(du, dv) + 1e-9
    th = np.clip(fisheye_theta(r, f, k1), 0, np.radians(89))
    return np.stack([np.cos(th), -np.sin(th) * du / r, -np.sin(th) * dv / r], -1)


def attitude_matrix(yaw_deg, nose_down_deg, left_down_deg):
    return rot_z(np.radians(yaw_deg)) @ rot_y(np.radians(nose_down_deg)) @ rot_x(-np.radians(left_down_deg))


GEOMETRY_KEYS = ("f", "k1", "cy", "mount_tilt_deg", "turf_half_width", "turf_center_y", "end_wall_x", "z_offset",
                 "end_panel_half_width")
GRID_W, GRID_H = 64, 48


def label_real(image, crop, pole_mask):
    """-1 ignore, 0 white wall/walkway/netting, 1 turf, 2 lime end wall, on the GRID over the raw frame."""
    frame = full_frame(image, crop)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lab = np.full((FRAME_H, FRAME_W), -1, np.int8)
    lab[(s < 60) & (v > 140)] = 0
    lab[(h >= 33) & (h <= 60) & (s > 80) & (v > 40) & (v < 150)] = 1
    lab[(h >= 25) & (h <= 45) & (s > 70) & (v >= 150)] = 2
    lab[:crop] = -1
    if pole_mask is not None:
        lab[crop:][cv2.dilate(pole_mask, np.ones((9, 9), np.uint8)) > 0] = -1
    return cv2.resize(lab, (GRID_W, GRID_H), interpolation=cv2.INTER_NEAREST)


def sample_geometry_frames(data, per_trial, seed=0):
    rng = np.random.default_rng(seed)
    labels, poses = [], []
    for t in CONTINUOUS_TRIALS:
        d, log, meta = load_log(data, t)
        vxb, vyb = body_velocity(log)
        for i in rng.choice(len(log), min(per_trial, len(log)), replace=False):
            e = log[i]
            image = cv2.imread(str(d / e["image_path"]))
            mask_path = d / "masks" / Path(e["image_path"]).with_suffix(".png").name
            pole = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
            labels.append(label_real(image, meta["crop_top"], pole))
            st = e["state"]
            poses.append((st["x"], st["y"], st["z"], st["yaw"], -st["pitch"], -st["roll"]))
    return np.array(labels), np.array(poses, float)


def render_labels(params, poses):
    """Label grids (N, GRID_H, GRID_W) of the box room seen from each pose."""
    f, k1, cy, tilt, half_w, center_y, end_x, z_off, panel_w = params
    u, v = np.meshgrid((np.arange(GRID_W) + .5) * FRAME_W / GRID_W, (np.arange(GRID_H) + .5) * FRAME_H / GRID_H)
    rays = camera_rays(u, v, f, k1, cy) @ rot_y(np.radians(tilt)).T
    mats = np.stack([attitude_matrix(p[3], p[4], p[5]) for p in poses])
    d = np.einsum("nij,hwj->nhwi", mats, rays)
    o = poses[:, None, None, :3] + np.array([0, 0, z_off])
    dz = np.minimum(d[..., 2], -1e-6)
    t_floor = np.where(d[..., 2] < -1e-6, -o[..., 2] / dz, np.inf)
    dx = np.maximum(d[..., 0], 1e-6)
    t_end = np.where(d[..., 0] > 1e-6, (end_x - o[..., 0]) / dx, np.inf)
    y_floor = o[..., 1] + t_floor * d[..., 1]
    hit_end = o + t_end[..., None] * d
    lab = np.zeros(d.shape[:3], np.int8)
    floor_first = t_floor < t_end
    lab[floor_first & (np.abs(y_floor - center_y) < half_w)] = 1
    lab[~floor_first & (np.abs(hit_end[..., 1]) < panel_w) & (hit_end[..., 2] < 2.5)] = 2
    return lab


def guard_grid(guards):
    """Grid mask of pixels covered by any guard template, plus the bottom rows of clutter."""
    if not guards:
        return np.zeros((GRID_H, GRID_W), bool)
    alpha = np.max([g[..., 3] for g in guards], 0)
    alpha = cv2.dilate((alpha > 40).astype(np.uint8), np.ones((15, 15), np.uint8))
    return cv2.resize(alpha, (GRID_W, GRID_H), interpolation=cv2.INTER_NEAREST) > 0


def fit_geometry(data, guards, per_trial=10):
    from scipy.optimize import minimize

    labels, poses = sample_geometry_frames(data, per_trial)
    valid = (labels >= 0) & ~guard_grid(guards)[None]
    print(f"geometry: {len(labels)} frames, {valid.mean():.0%} of grid cells labelled")

    # Height comes from the flow deck's rangefinder and the principal point is the image centre,
    # so only the lens, the mount tilt and the room are free. Without these anchors the tilt trades
    # off against the principal row and the height against the turf width.
    free = ("f", "k1", "mount_tilt_deg", "turf_half_width", "turf_center_y", "end_wall_x", "end_panel_half_width")
    bounds = dict(f=(120, 500), k1=(-.1, .4), mount_tilt_deg=(-10, 25), turf_half_width=(.4, 2.5),
                  turf_center_y=(-.8, .8), end_wall_x=(2.5, 5.), end_panel_half_width=(.3, 1.5))
    fixed = dict(cy=FRAME_H / 2, z_offset=0.)

    def full(p):
        named = dict(fixed, **dict(zip(free, p)))
        return np.array([named[k] for k in GEOMETRY_KEYS])

    def mismatch(p):
        if any(not lo <= x <= hi for x, (lo, hi) in zip(p, (bounds[k] for k in free))):
            return 1.
        return float((render_labels(full(p), poses) != labels)[valid].mean())

    results = []
    for f0 in (200, 280, 360):
        for tilt0 in (0., 10.):
            for k0 in (0., .25):
                start = np.array([f0, k0, tilt0, 1., 0., 3.7, .8])
                step = np.array([40, .1, 5, .3, .2, .4, .2])
                simplex = np.vstack([start] + [start + np.diag(step)[i] for i in range(len(start))])
                res = minimize(mismatch, start, method="Nelder-Mead",
                               options=dict(maxiter=1500, initial_simplex=simplex, xatol=1e-3, fatol=1e-6))
                print(f"  start f={f0} tilt={tilt0} k1={k0}: mismatch {res.fun:.4f}  {np.round(res.x, 3)}", flush=True)
                results.append(res)
    results.sort(key=lambda r: r.fun)
    best = results[0]
    near = np.array([r.x for r in results if r.fun <= best.fun + .002])
    baseline = np.array([FRAME_H / 2 / np.tan(np.radians(40)), 0., 0., .93, 0., 3.7, 1.05])   # old 80-degree camera
    out = dict(zip(GEOMETRY_KEYS, (round(float(x), 4) for x in full(best.x))))
    out["mismatch"] = round(float(best.fun), 4)
    out["mismatch_current_sim_camera"] = round(mismatch(baseline), 4)
    out["spread_of_near_best_starts"] = dict(zip(free, (round(float(s), 3) for s in near.std(0))))
    out["near_best_starts"] = int(len(near))
    out["horizontal_fov_deg"] = round(float(np.degrees(2 * fisheye_theta(FRAME_W / 2, out["f"], out["k1"]))), 1)
    out["vertical_fov_deg"] = round(float(np.degrees(2 * fisheye_theta(FRAME_H / 2, out["f"], out["k1"]))), 1)
    print(f"geometry: {out}")
    return out


# ----------------------------------------------------------------------------- appearance

def extract_guards(data, stride=3, max_mad=12):
    """Per-trial RGBA templates of the static prop guards in raw-frame coordinates."""
    templates, noise, areas, names = [], [], [], []
    for t in CLEAN_TRIALS:
        d, log, meta = load_log(data, t)
        crop = meta["crop_top"]
        stack = np.stack([cv2.imread(str(d / e["image_path"])) for e in log[::stride]]).astype(np.float32)
        med = np.median(stack, 0)
        mad = np.median(np.abs(stack - med), 0).mean(2)
        b, g, r = med[..., 0], med[..., 1], med[..., 2]
        mask = ((mad < max_mad) & (med.max(2) < 120) & (g - np.maximum(r, b) < 18)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        keep = np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 600])
        rgba = np.zeros((FRAME_H, FRAME_W, 4), np.uint8)
        rgba[crop:, :, :3] = med.astype(np.uint8)
        alpha = cv2.GaussianBlur(keep.astype(np.float32), (5, 5), 0) * 255
        rgba[crop:, :, 3] = alpha.astype(np.uint8)
        templates.append(rgba)
        areas.append(keep[110 - crop:].mean())         # compare over the rows every trial has
        interior = cv2.erode(keep.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0   # away from vibrating edges
        if interior.any():
            noise.append(float(1.4826 * np.median(mad[interior])))
        names.append(t)
    areas = np.array(areas)
    lo, hi = np.percentile(areas, [15, 85])
    chosen = [i for i, a in enumerate(areas) if lo <= a <= hi]
    print(f"guards: kept {len(chosen)}/{len(areas)} templates (area {lo:.3f}-{hi:.3f})")
    return [templates[i] for i in chosen], [names[i] for i in chosen], float(np.median(noise))


def measure_colors(data, per_trial=6, seed=0):
    """Median BGR of turf, white wall, lime end wall and poles over real frames."""
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in ("turf", "white", "end_wall", "pole")}
    for t in CONTINUOUS_TRIALS:
        d, log, _ = load_log(data, t)
        for i in rng.choice(len(log), per_trial, replace=False):
            e = log[i]
            im = cv2.imread(str(d / e["image_path"]))
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(int)
            h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            mask_path = d / "masks" / Path(e["image_path"]).with_suffix(".png").name
            pole = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
            if pole is not None:
                acc["pole"].append(im[pole > 0])
                h = np.where(pole > 0, -1, h)
            acc["turf"].append(im[(h >= 33) & (h <= 60) & (s > 80) & (v > 40) & (v < 150)])
            acc["white"].append(im[(h >= 0) & (s < 60) & (v > 140)])
            acc["end_wall"].append(im[(h >= 25) & (h <= 45) & (s > 70) & (v >= 150)])
    out = {}
    for k, parts in acc.items():
        px = np.concatenate([p for p in parts if len(p)])
        out[k] = dict(bgr_median=np.median(px, 0).round(1).tolist(), bgr_std=px.std(0).round(1).tolist())
    print(f"colors: { {k: v['bgr_median'] for k, v in out.items()} }")
    return out


def correct_render_colors(cal, iterations=4):
    """Adjust geom colours until the lit MuJoCo render shows the measured camera colours."""
    import mujoco
    from simulation import make_course

    targets = {k: np.array(v["bgr_median"], float) for k, v in cal["colors"].items()}
    groups = dict(turf=("turf",), white=("left_wall", "right_wall", "end_wall", "ceiling"),
                  end_wall=("end_panel",), pole=("pole_1",))
    cal["render_colors"] = {k: v.tolist() for k, v in targets.items()}
    camera = CalibratedCamera(cal, np.random.default_rng(0))
    for it in range(iterations):
        model = make_course(mujoco, "center", 3.05, realism="calibrated", calibration=cal,
                            render_size=(camera.render_w, camera.render_h))
        data = mujoco.MjData(model)
        data.qpos[:3] = (.3, .0, .5)
        mujoco.mj_forward(model, data)
        rendered = {k: [] for k in groups}
        with mujoco.Renderer(model, camera.render_h, camera.render_w) as renderer:
            for name, *_ in CUBE_FACES:
                renderer.update_scene(data, camera=name)
                rgb = renderer.render()
                renderer.enable_segmentation_rendering()
                seg = renderer.render()[..., 0]
                renderer.disable_segmentation_rendering()
                for k, geoms in groups.items():
                    ids = [model.geom(g).id for g in geoms]
                    px = rgb[np.isin(seg, ids)]
                    if len(px):
                        rendered[k].append(px[:, ::-1])
        report = []
        for k, parts in rendered.items():
            if not parts:
                continue
            got = np.median(np.concatenate(parts), 0)
            current = np.array(cal["render_colors"][k], float)
            cal["render_colors"][k] = np.clip(current * targets[k] / np.maximum(got, 1), 0, 255).round(1).tolist()
            report.append(f"{k} {np.abs(got - targets[k]).max():.0f}")
        print(f"colour pass {it + 1}: max channel error " + ", ".join(report))
    return cal["render_colors"]


# ----------------------------------------------------------------------------- fit / load

def fit(args):
    out = Path(args.out)
    (out / "guards").mkdir(parents=True, exist_ok=True)
    guards, guard_trials, noise = extract_guards(args.data)
    for old in (out / "guards").glob("*.png"):
        old.unlink()
    for t, g in zip(guard_trials, guards):
        cv2.imwrite(str(out / "guards" / f"trial_{t:02d}.png"), g)
    cal_path = out / "calibration.json"
    previous = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
    cal = dict(
        source=dict(data=str(args.data), trials="1-68 (69-80 removed, see il_dataset/DATA_QUALITY.md)"),
        dynamics=fit_dynamics(args.data),
        attitude=fit_attitude(args.data),
        latency=fit_camera_latency(args.data, trials=range(39, 69, 3)),
        colors=measure_colors(args.data),
        noise=dict(pixel_std=round(noise, 2)),
        guards=dict(templates=[f"guards/trial_{t:02d}.png" for t in guard_trials]),
    )
    if args.skip_camera and "camera" in previous:
        cal["camera"] = previous["camera"]
    else:
        cal["camera"] = fit_geometry(args.data, guards)
    cal["guard_images"] = guards
    correct_render_colors(cal)
    del cal["guard_images"]
    cal_path.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {cal_path}")


def load_calibration(path=DEFAULT_OUT):
    path = Path(path)
    cal = json.loads((path / "calibration.json").read_text(encoding="utf-8"))
    cal["guard_images"] = [cv2.imread(str(path / p), cv2.IMREAD_UNCHANGED) for p in cal["guards"]["templates"]]
    return cal


# ----------------------------------------------------------------------------- rendering

# Cube-map faces on the drone body: name, view direction, image right, image up (x fwd, y left, z up).
CUBE_FACES = (
    ("fpv", (1, 0, 0), (0, -1, 0), (0, 0, 1)),
    ("fpv_left", (0, 1, 0), (1, 0, 0), (0, 0, 1)),
    ("fpv_right", (0, -1, 0), (-1, 0, 0), (0, 0, 1)),
    ("fpv_up", (0, 0, 1), (0, -1, 0), (-1, 0, 0)),
    ("fpv_down", (0, 0, -1), (0, -1, 0), (1, 0, 0)),
)


class CalibratedCamera:
    """Turns MuJoCo renders into receiver-like fisheye frames.

    MuJoCo renders five 90-degree faces of a cube map around the camera. This class looks up each
    output pixel's ray through the fitted fisheye, the mount tilt and the current attitude, then
    composites a real guard template, blurs like the analog link and adds the measured pixel noise.
    """

    render_fovy = 90.0

    def __init__(self, cal, rng, face_size=448):
        self.cal = cal
        self.rng = rng
        cam = cal["camera"]
        self.render_w = self.render_h = face_size
        u, v = np.meshgrid(np.arange(FRAME_W) + .5, np.arange(FRAME_H) + .5)
        self.rays = camera_rays(u, v, cam["f"], cam["k1"], cam["cy"]) @ rot_y(np.radians(cam["mount_tilt_deg"])).T
        self.faces = np.array([[f[1], f[2], f[3]] for f in CUBE_FACES], float)   # (5, 3 vectors, 3)
        self.guard = None

    def new_episode(self):
        guards = self.cal["guard_images"]
        self.guard = guards[self.rng.integers(len(guards))] if guards else None

    def maps(self, nose_down_deg, left_down_deg):
        rays = self.rays @ (rot_y(np.radians(nose_down_deg)) @ rot_x(-np.radians(left_down_deg))).T
        forward = np.einsum("hwk,fk->hwf", rays, self.faces[:, 0])
        face = np.argmax(forward, -1)
        fwd = np.take_along_axis(forward, face[..., None], -1)[..., 0]
        right = np.einsum("hwk,hwk->hw", rays, self.faces[face, 1])
        up = np.einsum("hwk,hwk->hw", rays, self.faces[face, 2])
        half = self.render_w / 2
        map_u = half + half * right / np.maximum(fwd, 1e-3)
        map_v = half - half * up / np.maximum(fwd, 1e-3)
        map_u = np.clip(map_u, 0, self.render_w - 1) + face * self.render_w     # faces side by side
        return map_u.astype(np.float32), map_v.astype(np.float32)

    def remap(self, atlas, nose_down_deg, left_down_deg):
        map_u, map_v = self.maps(nose_down_deg, left_down_deg)
        return cv2.remap(atlas, map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def finish(self, frame_bgr):
        if self.guard is not None:
            a = self.guard[..., 3:4].astype(np.float32) / 255
            frame_bgr = (frame_bgr * (1 - a) + self.guard[..., :3] * a).astype(np.uint8)
        frame_bgr = cv2.GaussianBlur(frame_bgr, (0, 0), sigmaX=1.2, sigmaY=.6)   # analog bandwidth
        noise = self.rng.normal(0, self.cal["noise"]["pixel_std"], frame_bgr.shape)
        frame_bgr = np.clip(frame_bgr + noise, 0, 255).astype(np.uint8)
        ok, jpg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return cv2.imdecode(jpg, cv2.IMREAD_COLOR)

    def frame(self, renderer, data, acceleration):
        att = self.cal["attitude"]
        nose_down = att["nose_down_deg_per_mps2"] * acceleration[0]
        left_down = att["left_down_deg_per_mps2"] * acceleration[1]
        views = []
        for name, *_ in CUBE_FACES:
            renderer.update_scene(data, camera=name)
            views.append(renderer.render())
        fisheye = self.remap(np.hstack(views), nose_down, left_down)
        return self.finish(cv2.cvtColor(fisheye, cv2.COLOR_RGB2BGR))


def bgr_to_rgba_string(bgr, alpha=1.0):
    b, g, r = (min(max(c / 255, 0), 1) for c in bgr)
    return f"{r:.3f} {g:.3f} {b:.3f} {alpha:g}"


# ----------------------------------------------------------------------------- compare

def compare(args):
    """Real frames next to nominal and calibrated sim frames from roughly the same spot."""
    import mujoco
    from simulation import make_course

    cal = load_calibration(args.out)
    rows = []
    for t, i in ((45, 20), (52, 60), (60, 30)):
        d, log, meta = load_log(args.data, t)
        real = full_frame(cv2.imread(str(d / log[i]["image_path"])), meta["crop_top"])
        st = log[i]["state"]
        views = [real]
        for realism in ("nominal", "calibrated"):
            camera = CalibratedCamera(cal, np.random.default_rng(0))
            model = make_course(mujoco, "slalom", 3.05, realism=realism, calibration=cal,
                                render_size=(camera.render_w, camera.render_h))
            data = mujoco.MjData(model)
            data.qpos[:3] = (st["x"], st["y"], .5)
            mujoco.mj_forward(model, data)
            if realism == "nominal":
                with mujoco.Renderer(model, 480, 640) as r:
                    r.update_scene(data, camera="fpv")
                    views.append(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
            else:
                camera.new_episode()
                with mujoco.Renderer(model, camera.render_h, camera.render_w) as r:
                    views.append(camera.frame(r, data, (0., 0.)))
        for v, name in zip(views, ("real", "sim: nominal", "sim: calibrated")):
            cv2.putText(v, f"{name}  (trial {t} x={st['x']:.2f} m)", (10, 470), cv2.FONT_HERSHEY_SIMPLEX,
                        .6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.line(v, (0, 110), (640, 110), (0, 0, 255), 1)
        rows.append(np.hstack(views))
    path = Path(args.out) / "compare.jpg"
    cv2.imwrite(str(path), np.vstack(rows))
    print(f"Wrote {path} (red line: the policy's 110-row crop)")


def sim_frames_at_real_poses(cal, realism, poses, seed=0):
    """Sim frames from logged real positions over randomly chosen pole layouts."""
    import mujoco
    from simulation import LAYOUTS, make_course

    rng = np.random.default_rng(seed)
    camera = CalibratedCamera(cal, rng) if realism == "calibrated" else None
    size = (camera.render_w, camera.render_h) if camera else (640, 480)
    frames = []
    layouts = [k for k in LAYOUTS if k != "open"]
    by_layout = {k: [] for k in layouts}
    for i, pose in enumerate(poses):
        by_layout[layouts[i % len(layouts)]].append(pose)
    for layout, group in by_layout.items():
        model = make_course(mujoco, layout, 3.05, realism=realism, calibration=cal,
                            camera_fovy=camera.render_fovy if camera else None, render_size=size)
        data = mujoco.MjData(model)
        with mujoco.Renderer(model, size[1], size[0]) as renderer:
            for x, y, accel in group:
                data.qpos[:3] = (x, y, .5)
                mujoco.mj_forward(model, data)
                if camera:
                    camera.new_episode()
                    frames.append(camera.frame(renderer, data, accel))
                else:
                    renderer.update_scene(data, camera="fpv")
                    frames.append(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
    return frames


def linear_probe_accuracy(a, b, folds=5, seed=0):
    """Cross-validated accuracy of a logistic regression telling feature set a from b (0.5 = identical)."""
    import torch

    x = torch.tensor(np.concatenate([a, b]), dtype=torch.float32)
    y = torch.tensor([0.] * len(a) + [1.] * len(b))
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    correct = 0
    for k in range(folds):
        test = order[k::folds]
        train = order[torch.isin(order, test, invert=True)]
        w = torch.zeros(x.shape[1], requires_grad=True)
        bias = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, bias], max_iter=200)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(x[train] @ w + bias, y[train]) + 1e-3 * w.square().sum()
            loss.backward()
            return loss
        opt.step(closure)
        correct += ((x[test] @ w + bias > 0).float() == y[test]).sum().item()
    return correct / len(x)


def frechet(a, b):
    from scipy.linalg import sqrtm
    mu = a.mean(0) - b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = sqrtm(ca @ cb).real
    return float(mu @ mu + np.trace(ca + cb - 2 * covmean))


def gap(args):
    """How far sim frames are from real frames, as the checkpoint's own encoder sees them."""
    import torch
    from dataloader import preprocess_frame
    from policy import FlowMatchingPolicy

    cal = load_calibration(args.out)
    policy = FlowMatchingPolicy.from_checkpoint(args.checkpoint)
    rng = np.random.default_rng(1)
    real, poses = [], []
    trials = [t for t in CLEAN_TRIALS if trial_dir(args.data, t).exists()]
    for t in rng.choice(trials, args.frames, replace=True):
        d, log, meta = load_log(args.data, int(t))
        i = int(rng.integers(5, len(log) - 5))
        real.append(full_frame(cv2.imread(str(d / log[i]["image_path"])), meta["crop_top"]))
        vx, vy = body_velocity(log[i - 1:i + 2])
        st = log[i]["state"]
        poses.append((min(st["x"], 3.0), float(np.clip(st["y"], -.6, .6)), ((vx[2] - vx[0]) / (2 * DT), (vy[2] - vy[0]) / (2 * DT))))
    sets = {"real": real,
            "sim nominal": sim_frames_at_real_poses(cal, "nominal", poses),
            "sim calibrated": sim_frames_at_real_poses(cal, "calibrated", poses)}

    def encode(frames):
        feats, cmds = [], []
        g = torch.Generator().manual_seed(0)
        for f in frames:
            image = preprocess_frame(f, policy.stats["crop_top"], tuple(policy.stats["image_size"])).to(policy.device)
            with torch.inference_mode():
                feats.append(policy.model.encoder(image)[0].float().cpu().numpy())
                cmds.append(policy.plan_observations(image, g)[0, 0, :2].cpu().numpy())
        return np.array(feats), np.array(cmds)

    encoded = {k: encode(v) for k, v in sets.items()}
    report = dict(checkpoint=str(args.checkpoint), frames=args.frames, sets={})
    for k, (feat, cmd) in encoded.items():
        row = dict(mean_vx=round(float(cmd[:, 0].mean()), 3), mean_abs_vy=round(float(np.abs(cmd[:, 1]).mean()), 3))
        if k != "real":
            row["probe_accuracy_vs_real"] = round(linear_probe_accuracy(encoded["real"][0], feat), 3)
            row["frechet_vs_real"] = round(frechet(encoded["real"][0], feat), 3)
        report["sets"][k] = row
        print(f"{k:15s} {row}")
    path = Path(args.out) / f"gap-{Path(args.checkpoint).parent.name}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fit", "compare", "gap"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-camera", action="store_true", help="keep the camera fit from the last run")
    parser.add_argument("--checkpoint", type=Path, default=HERE / "checkpoints" / "flow-dinov2" / "best.pt",
                        help="gap: policy whose encoder measures the sim-to-real gap")
    parser.add_argument("--frames", type=int, default=300, help="gap: frames per set")
    args = parser.parse_args()
    {"fit": fit, "compare": compare, "gap": gap}[args.command](args)


if __name__ == "__main__":
    main()
