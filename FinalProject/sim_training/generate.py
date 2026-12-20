"""Generate sim demonstration flights in the il_dataset format, in parallel.

Each flight: random layout + motion parameters + flow-deck scale error, the privileged expert flying
keyboard-style commands, pole features from per-pole geometry masks degraded like real masks.
Writes data/<name>/trial_NN/{data_log.json, pole_features.npy, metadata.json}; pole_flow.load_trial
reads them unchanged.

    python -m sim_training.generate --name sim_v1 --flights 2000 --workers 16
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")       # numpy otherwise commits ~700 MB per worker for 22 BLAS threads
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FLOW_SCALE = (0.85, 1.2)        # per-flight flow-deck distance scale measured on own flights (map_solve)


_ENV = None


def fly_one(args):
    """One flight; retried a few times on a transient error (e.g. a failed allocation when RAM is short)."""
    for attempt in range(4):
        try:
            return _fly_one(args)
        except (MemoryError, OSError, Exception) as e:     # noqa: BLE001
            err = e
            time.sleep(2 + 3 * attempt)
    return args[0], f"error: {type(err).__name__}: {err}"[:200], 0


def _fly_one(args):
    global _ENV
    index, seed, out_dir, noise_path, clean = args
    from sim_training.env import SimCourse
    from sim_training.expert.planner import Expert
    from sim_training.scene import mask_noise
    from pole_features import mask_features
    rng = np.random.default_rng([seed, 1])    # separate from env.rng (same seed would replay its numbers)
    if _ENV is None:                     # one sim per worker; each flight reseeds it
        _ENV = SimCourse(seed=seed)
    env = _ENV
    env.rng = np.random.default_rng(seed)
    noise = mask_noise.load(noise_path) if noise_path else mask_noise.load()
    for attempt in range(5):
        obs = env.reset()
        expert = Expert(env.poles, obs["pos"], env.rng)
        scale = float(rng.uniform(*FLOW_SCALE))
        log, feats = [], []
        start = env.motion.pos.copy()
        while not env.done:
            x, y = env.motion.pos
            nose, left = env.motion.tilt_deg()
            yaw = env.motion.yaw_deg
            masks = env.camera.pole_masks((x, y, env.height), env.poles, yaw, nose, left)
            m = None if clean else mask_noise.degrade(masks, rng, env.camera.step, noise)
            if clean or m is None:
                m = np.zeros(env.camera.shape, bool)
                for pm in masks:
                    m |= pm
            feats.append(mask_features(m.astype(np.uint8)))
            cmd = expert.act(env.motion, env.t)
            v = env.motion.to_world(env.motion.velocity)
            log.append(dict(timestep=len(log), timestamp=round(env.t, 4),
                            image_path=f"images/frame_{len(log):06d}.jpg",
                            state=dict(x=float(scale * (x - start[0])), y=float(scale * (y - start[1])), z=env.height,
                                       vx=float(scale * v[0]), vy=float(scale * v[1]), vz=0.0,
                                       roll=float(-left), pitch=float(-nose), yaw=float(yaw)),
                            action=[float(cmd[0]), float(cmd[1]), 0.0, 0.0]))
            env.step(cmd)
        if env.outcome in ("in_goal", "outside_goal"):
            break
    d = Path(out_dir) / f"trial_{index:02d}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "data_log.json").write_text(json.dumps(log))
    np.save(d / "pole_features.npy", np.array(feats, np.float32))
    meta = dict(source="sim_training", seed=seed, layout=env.poles, motif=env.motif, outcome=env.outcome,
                flow_scale=scale, axes=env.axes, heading=dict(on=env.motion.heading_on, yaw0=float(getattr(env.motion, "yaw0", 0.0)), rate_deg_s=float(getattr(env.motion, "yaw_rate", 0.0))), height=env.height, duration=env.t, frames=len(log),
                min_clearance=float(env.min_clearance) if np.isfinite(env.min_clearance) else None, noise=None if clean else noise,
                crop_top=110, collection_rate_hz=round(len(log) / max(env.t, 1e-6), 2))
    (d / "metadata.json").write_text(json.dumps(meta))
    return index, env.outcome, len(log)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="sim_v1")
    p.add_argument("--flights", type=int, default=2000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--noise", type=Path, default=None, help="mask noise params (default scene/noise.json)")
    p.add_argument("--clean", action="store_true", help="perfect geometry masks (ablation)")
    args = p.parse_args()
    out = HERE / "data" / args.name
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i + 1, args.seed + i, str(out), str(args.noise) if args.noise else None, args.clean) for i in range(args.flights)]
    t0, counts, frames = time.time(), {}, 0
    with mp.Pool(args.workers) as pool:
        for k, (i, outcome, n) in enumerate(pool.imap_unordered(fly_one, jobs, chunksize=4), 1):
            counts[outcome] = counts.get(outcome, 0) + 1
            frames += n
            if k % 100 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} flights, {frames} frames, {time.time() - t0:.0f} s, {counts}", flush=True)
    (out / "generation.json").write_text(json.dumps(dict(flights=args.flights, frames=frames, outcomes=counts,
                                                         seconds=round(time.time() - t0), clean=args.clean,
                                                         noise=str(args.noise)), indent=1))


if __name__ == "__main__":
    main()
