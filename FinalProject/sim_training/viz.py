"""Look at the first sim environment.

    python -m sim_training.viz video --episodes 4         # reports/sim_env_episodes.mp4
    python -m sim_training.viz overview --episodes 200    # reports/sim_env_overview.png + stats
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from sim_training.env import SimCourse
from sim_training.expert.planner import Expert
from sim_training.scene.layouts import COURSE, SCENE

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"
BLUE, ORANGE, AQUA = (224, 125, 37), (48, 114, 244), (148, 184, 0)     # BGR of the chart palette
INK, INK2 = (25, 25, 25), (102, 102, 102)
X0, X1, Y0, Y1 = -0.3, 3.45, -1.25, 1.25


def fly(env, layout=None):
    obs = env.reset(layout)
    expert = Expert(env.poles, obs["pos"], env.rng)
    frames = []
    while not env.done:
        cmd = expert.act(env.motion, env.t)
        frames.append(dict(obs, cmd=cmd))
        obs = env.step(cmd)
    frames.append(dict(obs, cmd=np.zeros(2)))
    return expert, frames


# ----------------------------------------------------------------------------- video

def to_px(x, y, w, h):
    return int((x - X0) / (X1 - X0) * w), int((Y1 - y) / (Y1 - Y0) * h)


def draw_map(env, expert, frames, k, w=700, h=470):
    img = np.full((h, w, 3), 255, np.uint8)
    s = w / (X1 - X0)
    lo, hi = COURSE["turf_y"]
    cv2.rectangle(img, to_px(X0, min(hi, Y1), w, h), to_px(X1, max(lo, Y0), w, h), (215, 235, 215), -1)
    gx, gh = COURSE["goal_x"], COURSE["goal_half"]
    cv2.rectangle(img, to_px(gx - gh, gh, w, h), to_px(gx + gh, -gh, w, h), INK2, 1)
    cv2.line(img, to_px(gx, Y1, w, h), to_px(gx, Y0, w, h), INK2, 1)
    cv2.line(img, to_px(X0, 0, w, h), to_px(X1, 0, w, h), (200, 200, 200), 1)
    for px, py in env.poles:
        c = to_px(px, py, w, h)
        cv2.circle(img, c, int(env.hit_r * s), (240, 215, 190), -1)
        cv2.circle(img, c, max(3, int(SCENE["pole_radius_m"] * s)), BLUE, -1)
    path = np.array([to_px(x, y, w, h) for x, y in expert.path], np.int32)
    cv2.polylines(img, [path], False, (170, 170, 170), 1, cv2.LINE_AA)
    trail = np.array([to_px(*f["pos"], w, h) for f in frames[:k + 1]], np.int32)
    cv2.polylines(img, [trail], False, ORANGE, 2, cv2.LINE_AA)
    f = frames[k]
    c = to_px(*f["pos"], w, h)
    cv2.circle(img, c, int(SCENE["guard_radius_m"] * s), INK, 1, cv2.LINE_AA)
    tip = to_px(f["pos"][0] + 2 * f["cmd"][0], f["pos"][1] + 2 * f["cmd"][1], w, h)
    cv2.arrowedLine(img, c, tip, AQUA, 2, cv2.LINE_AA, tipLength=.25)
    cv2.putText(img, "top view (forward ->, left up)   blue: poles   orange: flown   grey: planned   green arrow: command",
                (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, .38, INK2, 1, cv2.LINE_AA)
    return img


def draw_camera(env, f, w=640):
    m = f["mask"]
    cam = np.zeros(m.shape + (3,), np.uint8)
    cam[env.camera.guard] = (70, 70, 70)
    cam[m] = BLUE
    cam = cv2.resize(cam, (w, int(m.shape[0] * w / m.shape[1])), interpolation=cv2.INTER_NEAREST)
    bars = np.full((120, w, 3), 255, np.uint8)
    feats = f["features"]
    n = len(feats) // 2
    bw = w // n
    for b in range(n):
        cov, base = feats[b], feats[n + b]
        x0 = b * bw
        cv2.rectangle(bars, (x0 + 2, 110), (x0 + bw - 2, 110 - int(cov * 100)), BLUE, -1)
        if base > 0:
            yb = 10 + int(base * 100)
            cv2.line(bars, (x0 + 2, yb), (x0 + bw - 2, yb), ORANGE, 2)
    cv2.putText(bars, "features: bar = coverage per strip, orange = lowest pole pixel (lower = closer)",
                (6, 12), cv2.FONT_HERSHEY_SIMPLEX, .38, INK2, 1, cv2.LINE_AA)
    return np.vstack([cam, bars])


def video(args):
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "sim_env_episodes.mp4"
    W, H = 1360, 620
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 18, (W, H))
    env = SimCourse(seed=args.seed)
    for e in range(args.episodes):
        expert, frames = fly(env)
        ax = env.axes["lateral"]
        for k, f in enumerate(frames):
            canvas = np.full((H, W, 3), 255, np.uint8)
            canvas[40:40 + 470, 10:710] = draw_map(env, expert, frames, k)
            cam = draw_camera(env, f)
            canvas[40:40 + cam.shape[0], 715:715 + cam.shape[1]] = cam
            status = env.outcome if k == len(frames) - 1 else "flying"
            cv2.putText(canvas, f"episode {e + 1}  layout: {env.motif}   t {f['t']:.2f} s   cmd vx {f['cmd'][0]:.1f} vy {f['cmd'][1]:+.1f}"
                        f"   velocity {f['vel'][0]:+.2f} {f['vel'][1]:+.2f} m/s   {status}",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .55, INK, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"motion this episode: sideways gain {ax['gain']:.2f}, {ax['wn'] / 6.283:.2f} Hz, damping {ax['zeta']:.2f},"
                        f" delay {1000 * ax['delay_s']:.0f} ms   decision gaps resampled from real demos",
                        (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX, .45, INK2, 1, cv2.LINE_AA)
            writer.write(canvas)
        for _ in range(18):
            writer.write(canvas)
        print(f"episode {e + 1}: {env.motif}, {len(env.poles)} poles, {env.outcome} at {env.t:.1f} s")
    writer.release()
    print("saved", out)


# ----------------------------------------------------------------------------- overview

def overview(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    env = SimCourse(seed=args.seed)
    runs = []
    for e in range(args.episodes):
        expert, frames = fly(env)
        cmds = np.array([f["cmd"] for f in frames[:-1]])
        s = np.sign(cmds[:, 1]); s = s[s != 0]
        flips = np.count_nonzero(np.diff(s)) / max(env.t, 1e-6)
        runs.append(dict(poles=env.poles, motif=env.motif, outcome=env.outcome, t=env.t, flips=flips,
                         clearance=float(env.min_clearance), path=expert.path.tolist(),
                         trail=[f["pos"].tolist() for f in frames], frames=len(frames)))
    outcomes = {}
    for r in runs:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    stats = dict(episodes=len(runs), outcomes=outcomes,
                 median_time_s=float(np.median([r["t"] for r in runs])),
                 median_frames=float(np.median([r["frames"] for r in runs])),
                 median_flips_per_s=float(np.median([r["flips"] for r in runs])),
                 min_clearance_m=float(np.min([r["clearance"] for r in runs if np.isfinite(r["clearance"])])),
                 motifs={m: sum(r["motif"] == m for r in runs) for m in sorted({r["motif"] for r in runs})})
    print(json.dumps(stats, indent=1))
    (REPORTS / "sim_env_overview.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    fig, axes = plt.subplots(3, 4, figsize=(16, 8.4))
    colors = {"in_goal": "#00b894", "outside_goal": "#f47230", "collision": "#ec4647", "timeout": "#666666", "left_turf": "#666666"}
    for ax, r in zip(axes.ravel(), runs[:12]):
        ax.axhspan(-COURSE["goal_half"], COURSE["goal_half"], xmin=0, xmax=1, color="#f3f3f3", zorder=0)
        ax.axvline(COURSE["goal_x"], color="#999999", lw=.8)
        for px, py in r["poles"]:
            ax.add_patch(plt.Circle((px, py), SCENE["pole_radius_m"] + SCENE["guard_radius_m"], color="#cce3fd", zorder=1))
            ax.add_patch(plt.Circle((px, py), SCENE["pole_radius_m"], color="#257de0", zorder=2))
        p = np.array(r["path"]); t = np.array(r["trail"])
        ax.plot(p[:, 0], p[:, 1], color="#aaaaaa", lw=1, ls="--", zorder=3)
        ax.plot(t[:, 0], t[:, 1], color=colors.get(r["outcome"], "#191919"), lw=2, zorder=4)
        ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect("equal")
        ax.set_title(f"{r['motif']}: {r['outcome'].replace('_', ' ')}", fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle(f"First sim environment: 12 of {len(runs)} random courses flown by the expert   "
                 f"(blue: poles, light: no-go for the guards, dashed: plan, line: flown)", fontsize=11, x=.01, ha="left")
    fig.tight_layout()
    fig.savefig(REPORTS / "sim_env_overview.png", dpi=110)
    print("saved", REPORTS / "sim_env_overview.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("video", "overview"))
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    REPORTS.mkdir(exist_ok=True)
    globals()[args.what](args)


if __name__ == "__main__":
    main()
