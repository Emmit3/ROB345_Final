"""Closed-loop evaluation: fly a policy through random sim courses the way `player.py live` flies it.

    .venv/Scripts/python.exe -m sim_training.eval.closed_loop --policy pole-flow \
        --checkpoint checkpoints/pole-flow/model.pt [--rules plain] [--cbf 0.10] \
        --courses 100 --seed 5000 --noise sim_training/scene/noise_v2.json --workers 6 \
        --out sim_training/reports/closed_loop_<name>.json
    ... --policy rule [--cbf 0.10]     the rule alone (player.py live --model rule; also --rule-only)
    ... --policy expert                the privileged planner (expert/planner.py), an upper bound

What matches live flight
  policy stack  pole_flow.build_pole_policy (rule, or a pole-flow checkpoint combined with the rule per
                --rules; optional SafePolicy CBF with the KF pole tracker), wrapped in pole_flow.LivePoleFlow.
                Its 17.7 Hz rate limiter runs on sim time instead of the wall clock.
  timing        motion/timing.py "autonomous" profile. The drive loop sends one command per resampled real
                decision gap (64 ms median). The command is the policy's output for a frame captured one
                resampled capture-to-dispatch latency earlier (37 ms median), and that frame was captured
                after the previous send (true in all 5500 real decisions). Between sent frames the camera
                keeps delivering frames every 32 ms (31 fps, measured from the real policy_trace step gaps).
                The predict thread hands each frame to LivePoleFlow, which steps the policy when it is due.
                A step on an unsent frame changes the policy's state and the command the next send uses.
  pixels        none. Per-pole geometry masks, degraded with scene/mask_noise and turned into pole features
                as generate.py does. The CBF's pole tracker gets the same degraded mask, nearest-neighbour
                upsampled to the real 640 x 370 crop (safety_filter.detect works in full-resolution pixels).
  position      flow-deck estimate: a per-course scale error (generate.FLOW_SCALE) on the displacement from
                the start, held between radio log packets at 20 Hz (landing.position_log period). World
                frame, while commands are body frame and the heading drifts (env heading model), as live.
                Like live, SafePolicy assumes yaw 0.
  time limit    25 s of navigation (player.py live --seconds default).

Same seed -> same courses. Course i uses seed + i for the env (layout, motion parameters, start, height,
guard template, heading, wobble). Separate streams drive the decision timeline, the mask noise (reseeded per
frame), the flow-deck scale and the pose phase. So every policy meets the same course, motion draws,
timing and per-frame noise draws.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")       # as generate.py: one BLAS thread per worker (memory, no oversubscription)
import argparse
import hashlib
import io
import json
import multiprocessing as mp
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SIM = Path(__file__).resolve().parents[1]
ROOT = SIM.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pole_features import mask_features  # noqa: E402
from sim_training.env import SimCourse  # noqa: E402
from sim_training.generate import FLOW_SCALE  # noqa: E402
from sim_training.motion.timing import HERE as TIMING_DIR, DecisionClock  # noqa: E402
from sim_training.scene import mask_noise  # noqa: E402
from sim_training.scene.pole_camera import CROP_TOP, FRAME_H, FRAME_W  # noqa: E402
from sim_training.eval.track_expiry import DEFAULT_MATCH_RADIUS_M, VisibleMissPoleTracker  # noqa: E402

OUTCOMES = ("in_goal", "outside_goal", "collision", "left_turf", "timeout")
CAMERA_PERIOD_S = 0.032     # real frame period: policy_trace step gaps cluster at 32.0 / 64.1 / 96.1 ms
POSE_RATE_HZ = 20.0         # keyboard_control_IL.CONTROL_RATE_HZ, the stateEstimate log period in flight
LIVE_SECONDS = 25.0         # player.DEFAULT_NAVIGATION_SECONDS
FLIP_DEADBAND = 0.05        # m/s: |vy| at or below this counts as "no side" for the flip count
DEFAULT_NOISE = SIM / "scene" / "noise_v2.json"
STREAM_TIMELINE, STREAM_NOISE, STREAM_FLOW, STREAM_EXPERT = 1, 2, 3, 4
VERSION_FILES = [SIM / f for f in ("env.py", "motion/model.py", "motion/params.json", "motion/timing.py",
                                   "motion/timing.npz", "scene/layouts.py", "scene/pole_camera.py",
                                   "scene/fisheye.py", "scene/mask_noise.py", "scene/scene.json",
                                   "expert/planner.py", "eval/closed_loop.py")] + \
                [ROOT / f for f in ("pole_flow.py", "rule_policy.py", "safety_filter.py", "pole_features.py")]


def file_versions(cfg):
    """Short sha256 of every file the result depends on (sim, policy code, noise params, checkpoint), so
    reports made on different sim versions are not compared by mistake."""
    files = list(VERSION_FILES)
    if cfg.get("tracker_miss_limit") is not None:
        files.append(SIM / "eval" / "track_expiry.py")
    if cfg["noise_source"] not in ("clean", "mask_noise.DEFAULT"):
        files.append(Path(cfg["noise_source"]))
    if cfg["checkpoint"]:
        files.append(Path(cfg["checkpoint"]))
    out = {}
    for f in files:
        try:
            key = str(f.resolve().relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            key = str(f)
        out[key] = hashlib.sha256(f.read_bytes()).hexdigest()[:12] if f.is_file() else None
    return out


# ----------------------------------------------------------------------------- sim pieces
class EvalCourse(SimCourse):
    """SimCourse whose observe() keeps only the pose; per-pole masks are made on demand (one camera pass
    per frame, and none for the expert)."""

    def observe(self):
        nose, left = self.motion.tilt_deg()
        self.last = dict(t=self.t, pos=self.motion.pos.copy(), vel=self.motion.velocity.copy(),
                         tilt=(nose, left), yaw=float(getattr(self.motion, "yaw_deg", 0.0)), features=None)
        return self.last

    def pole_masks(self):
        o = self.last
        return self.camera.pole_masks((o["pos"][0], o["pos"][1], self.height), self.poles, o["yaw"], *o["tilt"])


class SendClock:
    """Replaces env.clock: env.step asks it when the command leaves and when the next frame comes."""
    latency = gap = 0.0

    def next_latency(self):
        return self.latency

    def next_gap(self):
        return self.gap


def timeline(rng, profile, t_max, camera_period):
    """Frame times, and for frames the drive loop sends, their capture-to-dispatch latency (NaN = not sent).

    Send k leaves at s_k = s_(k-1) + gap (resampled). Its frame was captured `latency` earlier (resampled
    given latency <= gap: the drive loop only takes frames captured after its previous send). Unsent camera
    frames fill the time between sent frames every `camera_period` (counted back from the sent frame)."""
    clock = DecisionClock(profile, rng)
    pool = clock.latency

    def latency_at_most(g):
        if pool is None:
            return 0.0
        draws = rng.choice(pool, 64)
        ok = draws[draws <= g]
        return float(ok[0]) if len(ok) else float(g)

    times, lats = [0.0], [latency_at_most(np.inf)]
    s_prev, f_prev = lats[0], 0.0
    while f_prev < t_max:
        s = s_prev + clock.next_gap()
        lat = latency_at_most(s - s_prev)
        f = s - lat
        if camera_period > 0:
            extra, j = [], 1
            while f - j * camera_period > f_prev + 0.5 * camera_period:
                extra.append(f - j * camera_period)
                j += 1
            times += extra[::-1]
            lats += [np.nan] * len(extra)
        times.append(f)
        lats.append(lat)
        s_prev, f_prev = s, f
    return np.array(times), np.array(lats)


class SimFrame:
    """Stands in for the BGR frame. Shaped like the cropped mask (370 rows, so no component crops it again).
    Carries the pole features and the degraded mask, upsampled on demand for the CBF / pole tracker."""
    shape = (FRAME_H - CROP_TOP, FRAME_W)

    def __init__(self, grid_mask, features, step):
        self.grid, self.features, self.step, self._full = grid_mask, features, step, None

    def fullres(self):
        if self._full is None:
            m = np.repeat(np.repeat(self.grid, self.step, 0), self.step, 1)
            self._full = m[:self.shape[0], :self.shape[1]].astype(np.uint8)
        return self._full


def count_flips(vy, deadband):
    """Left/right reversals in a command sequence, ignoring commands with |vy| <= deadband."""
    v = np.asarray(vy, float)
    s = np.sign(v[np.abs(v) > deadband])
    return int(np.count_nonzero(np.diff(s))) if len(s) > 1 else 0


# ----------------------------------------------------------------------------- worker
_W = {}


def init_worker(cfg):
    """Pool initializer. An exception here would make the Pool respawn workers forever, so it is kept and
    raised by the first fly_course call instead."""
    try:
        _init_worker(cfg)
    except Exception:  # noqa: BLE001
        import traceback
        _W["init_error"] = traceback.format_exc()


def _init_worker(cfg):
    _W.clear()
    _W["cfg"] = cfg
    now = file_versions(cfg)          # a file changed since the run started: flag every row of this worker
    _W["changed"] = sorted(k for k, v in cfg["versions"].items() if now.get(k) != v)
    _W["env"] = EvalCourse(seed=0, profile=cfg["profile"], **({} if cfg["heading"] else dict(heading=False)))
    if cfg["policy"] == "expert":
        return
    import torch
    torch.set_num_threads(1)
    import pole_flow
    clock = SimpleNamespace(now=0.0)
    # LivePoleFlow reads time.perf_counter() for its rate limiter; give it sim time (this process only)
    pole_flow.time = SimpleNamespace(perf_counter=lambda: clock.now)
    # map checkpoints mask the frame inside PoleFlowPolicy: hand them the sim mask instead
    pole_flow.pole_mask_hsv = lambda frame, color: frame.fullres()
    model = "rule" if cfg["policy"] == "rule" else cfg["checkpoint"]
    if problem := pole_flow.pole_policy_problem(model, cfg["rules"], cfg["cbf"]):
        raise ValueError(problem)
    policy, inner = pole_flow.build_pole_policy(model, cfg["rules"], cfg["cbf"], tracker=cfg["tracker"],
                                                device=cfg["device"], samples=cfg["samples"])
    rule = inner if model == "rule" else inner.rule
    rule.features = lambda frame: frame.features            # RulePolicy.features(frame_bgr) -> sim features
    if policy is not inner:                                  # SafePolicy masks the frame for its tracker
        policy.mask_fn = lambda crop, color: crop.fullres()
        if cfg.get("tracker_miss_limit") is not None:
            policy.map = VisibleMissPoleTracker(cfg["tracker_miss_limit"], cfg["tracker_match_radius"])
    _W.update(clock=clock, pole_flow=pole_flow, policy=policy, inner=inner, torch=torch)


def fly_course(index):
    if "init_error" in _W:
        raise RuntimeError("worker setup failed:\n" + _W["init_error"])
    cfg, env = _W["cfg"], _W["env"]
    seed = cfg["seed"] + index
    wall0 = time.perf_counter()
    env.rng = np.random.default_rng(seed)          # same draws as SimCourse(seed=seed).reset()
    env.reset()
    send = SendClock()
    env.clock = send
    times, lats = timeline(np.random.default_rng([seed, STREAM_TIMELINE]), cfg["profile"],
                           cfg["seconds"] + 1.0, cfg["camera_period"])
    frng = np.random.default_rng([seed, STREAM_FLOW])
    scale = float(frng.uniform(*cfg["flow_scale"])) if cfg["flow_scale"] else 1.0
    pose_T = 1.0 / cfg["pose_rate"] if cfg["pose_rate"] > 0 else 0.0
    phase = float(frng.uniform(0, pose_T)) if pose_T else 0.0
    start = env.motion.pos.copy()
    hist_t, hist_p = [0.0], [start.copy()]
    learned = cfg["policy"] != "expert"
    row = dict(course=index, seed=seed, motif=env.motif, n_poles=len(env.poles),
               poles=[[round(x, 3), round(y, 3)] for x, y in env.poles], flow_scale=round(scale, 4),
               height=round(env.height, 3), start_y=round(float(start[1]), 4),
               lateral={k: round(v, 4) for k, v in env.axes["lateral"].items()})
    if learned:
        clock, policy, inner = _W["clock"], _W["policy"], _W["inner"]
        clock.now = 0.0
        live = _W["pole_flow"].LivePoleFlow(policy)
        live.observe_xy(0.0, 0.0)                  # flow-deck estimate when navigation begins
        with redirect_stdout(io.StringIO()):
            live.begin()                           # resets the policy stack, as at the end of the takeoff hover
        if hasattr(inner, "g"):                    # sampler noise: one seed per course (live: always 0)
            inner.g = _W["torch"].Generator(device=inner.dev).manual_seed(seed)
        cbf0 = (getattr(policy, "interventions", 0), getattr(policy, "frames", 0))
    else:
        from sim_training.expert.planner import Expert
        try:
            expert = Expert(env.poles, start, np.random.default_rng([seed, STREAM_EXPERT]))
        except RuntimeError as e:
            return dict(row, outcome="error", error=str(e), t_end=0.0, min_clearance=None), {}
    sent = np.zeros(2)
    last_send = -np.inf
    send_t, send_lat, send_vy, eff_lat, send_step = [], [], [], [], []
    traj = []
    for i in range(len(times) - 1):
        o = times[i]
        is_send = not np.isnan(lats[i])
        if learned:
            if pose_T:                             # newest radio packet at or before this frame
                p = max(phase + np.floor((o - phase) / pose_T) * pose_T, 0.0)
                ts, ps = hist_t[-8:], np.array(hist_p[-8:])
                est = np.array([np.interp(p, ts, ps[:, 0]), np.interp(p, ts, ps[:, 1])])
            else:
                est = hist_p[-1]
            est = scale * (est - start)
            live.observe_xy(float(est[0]), float(est[1]))
            masks = env.pole_masks()
            m = None if cfg["clean"] else mask_noise.degrade(
                masks, np.random.default_rng([seed, STREAM_NOISE, i]), env.camera.step, cfg["noise"])
            if m is None:
                m = np.zeros(env.camera.shape, bool)
                for pm in masks:
                    m |= pm
            frame = SimFrame(m, mask_features(m.astype(np.uint8)), env.camera.step)
            clock.now = o
            cmd = np.asarray(live.plan_frame(frame), float)[0, :2]
        elif is_send:
            cmd = np.asarray(expert.act(env.motion, env.t), float)[:2]
        if is_send:
            sent = cmd.copy()
            last_send = o + lats[i]
            send.latency = float(lats[i])
            send_t.append(last_send)
            send_lat.append(float(lats[i]))
            send_vy.append(float(sent[1]))
            if learned:                            # image-to-command age: frame of the step that made it
                eff_lat.append(last_send - live.trace[-1]["t"])
                send_step.append(len(live.trace))
        else:                                      # nothing new leaves: repeat the last send (a no-op)
            send.latency = max(0.0, last_send - o)
        send.gap = float(times[i + 1] - o)
        if cfg["trajectories"]:
            traj.append([round(o, 3), round(float(hist_p[-1][0]), 3), round(float(hist_p[-1][1]), 3),
                         round(float(sent[0]), 3), round(float(sent[1]), 3), int(is_send)])
        env.step(sent)
        hist_t.append(env.t)
        hist_p.append(env.motion.pos.copy())
        if not env.done and env.t >= cfg["seconds"] - 1e-9:
            env._end("timeout")
        if env.done:
            break
    if not env.done:
        env._end("timeout")
    dur = max(env.t, 1e-6)
    vy = np.array(send_vy)
    row.update(outcome=env.outcome, t_end=round(env.t, 3),
               min_clearance=round(float(env.min_clearance), 4) if np.isfinite(env.min_clearance) else None,
               contact=None if env.contact is None else int(env.contact), final_pos=[round(float(v), 3) for v in env.motion.pos],
               final_yaw_deg=round(float(getattr(env.motion, "yaw_deg", 0.0)), 2),
               frames=i + 1, decisions=len(send_t),
               policy_steps=len(live.trace) if learned else len(send_t),
               flips_per_s=round(count_flips(vy, FLIP_DEADBAND) / dur, 3),
               sign_flips_per_s=round(count_flips(vy, 0.0) / dur, 3),
               mean_abs_vy=round(float(np.abs(vy).mean()), 4) if len(vy) else 0.0)
    if learned:
        row["cbf_interventions"] = getattr(policy, "interventions", 0) - cbf0[0]
        if cfg.get("tracker_miss_limit") is not None:
            row["expired_pole_estimates"] = policy.map.expired_positions
        row["rule_overrides"] = int(getattr(inner, "overrides", 0))
        row["side_changes"] = int(np.count_nonzero(np.diff([r.get("side", 0) for r in live.trace]))) \
            if len(live.trace) > 1 else 0
        # staleness: sends that repeat the previous send's policy step; policy steps never sent
        row["repeat_sends"] = int(np.count_nonzero(np.diff(send_step) == 0)) if len(send_step) > 1 else 0
        row["unsent_steps"] = len(live.trace) - len(set(send_step))
    if cfg["trajectories"]:
        row["trajectory"] = dict(columns=["t", "x", "y", "sent_vx", "sent_vy", "sent"], rows=traj)
    if _W.get("changed"):
        row["files_changed_since_start"] = _W["changed"]
    row["wall_s"] = round(time.perf_counter() - wall0, 3)
    step_t = [r["t"] for r in live.trace] if learned else send_t
    timing = dict(send_gap=np.diff(send_t).tolist(), latency=send_lat, step_gap=np.diff(step_t).tolist(),
                  eff_latency=eff_lat, frames=row["frames"], sim_s=float(env.t))
    return row, timing


# ----------------------------------------------------------------------------- summary
def _stats(v):
    v = np.asarray(v, float)
    if not len(v):
        return None
    return dict(n=int(len(v)), median_ms=round(1000 * float(np.median(v)), 1),
                p10_ms=round(1000 * float(np.percentile(v, 10)), 1),
                p90_ms=round(1000 * float(np.percentile(v, 90)), 1), mean_ms=round(1000 * float(v.mean()), 1))


def summarize(rows, timings, cfg, wall_s):
    n = len(rows)
    counts = {k: sum(r["outcome"] == k for r in rows) for k in OUTCOMES}
    errors = sum(r["outcome"] == "error" for r in rows)
    clear = [r["min_clearance"] for r in rows if r.get("min_clearance") is not None]
    goal_t = [r["t_end"] for r in rows if r["outcome"] == "in_goal"]
    cross_t = [r["t_end"] for r in rows if r["outcome"] in ("in_goal", "outside_goal")]
    ok = [r for r in rows if r["outcome"] != "error"]
    pooled = {k: [x for t in timings if t for x in t[k]] for k in ("send_gap", "latency", "step_gap", "eff_latency")}
    sim_s = sum(t["sim_s"] for t in timings if t)
    frames = sum(t["frames"] for t in timings if t)
    med = lambda key: round(float(np.median([r[key] for r in ok])), 3) if ok else None  # noqa: E731
    s = dict(courses=n, counts=dict(counts, error=errors), rates={k: round(counts[k] / n, 4) for k in OUTCOMES},
             in_goal_rate=round(counts["in_goal"] / n, 4),
             median_min_clearance_m=round(float(np.median(clear)), 4) if clear else None,
             p10_min_clearance_m=round(float(np.percentile(clear, 10)), 4) if clear else None,
             courses_with_poles=len(clear),
             median_time_to_goal_s=round(float(np.median(goal_t)), 2) if goal_t else None,
             median_time_to_line_s=round(float(np.median(cross_t)), 2) if cross_t else None,
             median_flips_per_s=med("flips_per_s"), mean_flips_per_s=round(float(np.mean([r["flips_per_s"] for r in ok])), 3) if ok else None,
             median_sign_flips_per_s=med("sign_flips_per_s"),
             wall_s=round(wall_s, 1), median_wall_s_per_course=med("wall_s"),
             worker_s_per_course=round(wall_s * cfg["workers"] / max(n, 1), 3))
    changed = sorted({f for r in rows for f in r.get("files_changed_since_start", [])})
    if changed:
        s["files_changed_during_run"] = changed
    if cfg["policy"] != "expert" and ok:
        steps = sum(r["policy_steps"] for r in ok)
        s["cbf_intervention_rate"] = round(sum(r.get("cbf_interventions", 0) for r in ok) / max(steps, 1), 4)
        s["rule_override_rate"] = round(sum(r.get("rule_overrides", 0) for r in ok) / max(steps, 1), 4)
        dec = sum(r["decisions"] for r in ok)
        s["repeat_send_fraction"] = round(sum(r.get("repeat_sends", 0) for r in ok) / max(dec, 1), 4)
        s["unsent_step_fraction"] = round(sum(r.get("unsent_steps", 0) for r in ok) / max(steps, 1), 4)
    z = np.load(TIMING_DIR / "timing.npz")
    ref = dict(decision_gap=_stats(z["auto_gaps" if cfg["profile"] != "demo" else "demo_gaps"]),
               capture_to_dispatch=_stats(z["auto_latency"]) if cfg["profile"] != "demo" else None)
    tim = dict(decisions_per_s=round(sum(len(t["send_gap"]) + 1 for t in timings if t) / max(sim_s, 1e-6), 2),
               policy_steps_per_s=round(sum(len(t["step_gap"]) + 1 for t in timings if t) / max(sim_s, 1e-6), 2),
               camera_frames_per_s=round(frames / max(sim_s, 1e-6), 2),
               decision_gap=_stats(pooled["send_gap"]), capture_to_dispatch=_stats(pooled["latency"]),
               policy_step_gap=_stats(pooled["step_gap"]), image_to_command=_stats(pooled["eff_latency"]),
               profile_reference=ref)
    return s, tim


def one_line(name, s):
    r = s["rates"]
    clear = f"{s['median_min_clearance_m']:.3f} m" if s["median_min_clearance_m"] is not None else "n/a"
    fin = f"{s['median_time_to_goal_s']:.1f} s" if s["median_time_to_goal_s"] is not None else "n/a"
    err = f" | errors {s['counts']['error']}" if s["counts"]["error"] else ""
    return (f"{name}: in_goal {r['in_goal']:.1%} ({s['counts']['in_goal']}/{s['courses']}) | outside {r['outside_goal']:.1%}"
            f" | collision {r['collision']:.1%} | left_turf {r['left_turf']:.1%} | timeout {r['timeout']:.1%}"
            f" | med clearance {clear} | med finish {fin} | flips {s['median_flips_per_s']:.2f}/s"
            f" | {s['median_wall_s_per_course']:.2f} s/course{err}")


# ----------------------------------------------------------------------------- CLI
def default_name(a):
    if a.policy == "expert":
        name = "expert"
    elif a.policy == "rule":
        name = "rule"
    else:
        name = f"{Path(a.checkpoint).parent.name}_{a.rules}"
    if a.cbf is not None and a.policy != "expert":
        name += f"_cbf{a.cbf:.2f}"
    if a.tracker_miss_limit is not None:
        name += f"_miss{a.tracker_miss_limit}_r{a.tracker_match_radius:g}"
    if a.profile != "autonomous":
        name += f"_{a.profile}"
    if a.clean:
        name += "_clean"
    return name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=("pole-flow", "rule", "expert"), default="pole-flow")
    p.add_argument("--checkpoint", help="pole-flow model.pt (for --policy pole-flow)")
    p.add_argument("--rules", choices=("plain", "guard", "commit"), default="plain",
                   help="how the rule combines with the model (pole_flow.RULES)")
    p.add_argument("--rule-only", action="store_true", help="fly the rule alone (same as --policy rule)")
    p.add_argument("--cbf", type=float, metavar="CLEARANCE_M", help="CBF safety filter clearance (live: 0.10)")
    p.add_argument("--tracker", choices=("kf", "simple"), default="kf", help="pole memory for --cbf")
    p.add_argument("--tracker-miss-limit", type=int, metavar="N",
                   help="experiment: expire a track after N consecutive visible checks with no supporting detection")
    p.add_argument("--tracker-match-radius", type=float, default=DEFAULT_MATCH_RADIUS_M, metavar="M",
                   help=f"nearby detection radius in metres for the expiry experiment (default {DEFAULT_MATCH_RADIUS_M:g})")
    p.add_argument("--samples", type=int, default=1, help="plans per model call (live default 1)")
    p.add_argument("--courses", type=int, default=100)
    p.add_argument("--seed", type=int, default=5000, help="course i uses seed + i")
    p.add_argument("--noise", type=Path, help=f"mask noise params (default {DEFAULT_NOISE.name} if present, "
                                              "else mask_noise.DEFAULT)")
    p.add_argument("--clean", action="store_true", help="perfect geometry masks (no mask noise)")
    p.add_argument("--profile", choices=("autonomous", "demo"), default="autonomous",
                   help="decision timing (motion/timing.py); autonomous = live closed loop")
    p.add_argument("--camera-fps", type=float, default=1.0 / CAMERA_PERIOD_S,
                   help="camera frames between sends that the policy may step on (0: only sent frames)")
    p.add_argument("--pose-rate", type=float, default=POSE_RATE_HZ,
                   help="Hz of the flow-deck position packets (0: exact position at every frame)")
    p.add_argument("--flow-scale", type=float, nargs=2, default=list(FLOW_SCALE), metavar=("LO", "HI"),
                   help="per-course flow-deck distance scale range (1 1: none)")
    p.add_argument("--seconds", type=float, default=LIVE_SECONDS, help="navigation time limit")
    p.add_argument("--no-heading", action="store_true", help="no heading drift (env heading=False)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--name", help="label for the summary and default output file")
    p.add_argument("--out", type=Path, help="JSON report (default sim_training/reports/closed_loop_<name>.json)")
    p.add_argument("--trajectories", action="store_true", help="store each course's path in the JSON")
    a = p.parse_args(argv)
    if a.rule_only:
        a.policy = "rule"
    if a.policy == "pole-flow":
        if not a.checkpoint:
            p.error("--policy pole-flow needs --checkpoint")
        if not Path(a.checkpoint).is_file():       # the rest is checked by pole_policy_problem in the workers
            p.error(f"--checkpoint {a.checkpoint}: no such file")
    elif a.policy == "rule" and a.rules != "plain":
        p.error("--rules applies to a pole-flow checkpoint, not to the rule alone")
    if a.cbf is not None and not (np.isfinite(a.cbf) and a.cbf >= 0):
        p.error("--cbf takes the guard-to-pole clearance in metres (0 or more)")
    if a.policy == "expert" and a.cbf is not None:
        p.error("--cbf is not used with the expert")
    if a.tracker_miss_limit is not None and (a.tracker_miss_limit < 1 or a.cbf is None or a.tracker != "kf"):
        p.error("--tracker-miss-limit must be positive and requires --cbf with the kf tracker")
    if not np.isfinite(a.tracker_match_radius) or a.tracker_match_radius <= 0:
        p.error("--tracker-match-radius must be finite and positive")
    if a.courses < 1 or a.workers < 1 or a.seconds <= 0:
        p.error("--courses, --workers and --seconds must be positive")

    noise_src = "clean"
    noise = dict(mask_noise.DEFAULT)
    if not a.clean:
        path = a.noise or (DEFAULT_NOISE if DEFAULT_NOISE.exists() else None)
        if path is not None and Path(path).exists():
            noise, noise_src = mask_noise.load(path), str(path)
        else:
            noise_src = "mask_noise.DEFAULT"
            print(f"mask noise: {path or DEFAULT_NOISE} not found, using mask_noise.DEFAULT", flush=True)
    name = a.name or default_name(a)
    out = a.out or SIM / "reports" / f"closed_loop_{name}.json"
    cfg = dict(policy=a.policy, checkpoint=str(a.checkpoint) if a.checkpoint else None, rules=a.rules,
               cbf=a.cbf, tracker=a.tracker, samples=a.samples, seed=a.seed, courses=a.courses,
               noise=noise, noise_source=noise_src, clean=a.clean, profile=a.profile,
               camera_period=1.0 / a.camera_fps if a.camera_fps > 0 else 0.0, pose_rate=a.pose_rate,
               flow_scale=None if a.flow_scale == [1.0, 1.0] else list(a.flow_scale), seconds=a.seconds,
               device=a.device, workers=min(a.workers, a.courses), trajectories=a.trajectories,
               heading=not a.no_heading)
    if a.tracker_miss_limit is not None:
        cfg.update(tracker_miss_limit=a.tracker_miss_limit, tracker_match_radius=a.tracker_match_radius)
    cfg["versions"] = file_versions(cfg)
    print(f"{name}: {a.courses} courses from seed {a.seed}, {cfg['workers']} workers, timing {a.profile}, "
          f"noise {noise_src}", flush=True)

    t0 = time.perf_counter()
    results = []
    every = max(1, a.courses // 10)
    if cfg["workers"] == 1:
        init_worker(cfg)
        it = map(fly_course, range(a.courses))
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(cfg["workers"], initializer=init_worker, initargs=(cfg,))
        it = pool.imap_unordered(fly_course, range(a.courses))
    try:
        for k, res in enumerate(it, 1):
            results.append(res)
            if k % every == 0 or k == a.courses:
                c = {}
                for r, _ in results:
                    c[r["outcome"]] = c.get(r["outcome"], 0) + 1
                print(f"  {k}/{a.courses} courses, {time.perf_counter() - t0:.0f} s, {c}", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    wall = time.perf_counter() - t0
    results.sort(key=lambda r: r[0]["course"])
    rows, timings = [r for r, _ in results], [t for _, t in results]
    summary, timing = summarize(rows, timings, cfg, wall)
    report = dict(name=name, created=time.strftime("%Y-%m-%d %H:%M:%S"), command=" ".join(sys.argv),
                  config=cfg, summary=summary, timing=timing, courses=rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(one_line(name, summary))
    if summary.get("files_changed_during_run"):
        print(f"  WARNING: files changed while this ran (mixed sim versions): {summary['files_changed_during_run']}")
    print(f"  decisions {timing['decisions_per_s']}/s (gap median {timing['decision_gap']['median_ms']} ms), "
          f"policy steps {timing['policy_steps_per_s']}/s, capture-to-dispatch median "
          f"{timing['capture_to_dispatch']['median_ms']} ms"
          + (f", image-to-command median {timing['image_to_command']['median_ms']} ms" if timing["image_to_command"] else ""))
    print(f"saved {out}")
    return report


if __name__ == "__main__":
    main()
