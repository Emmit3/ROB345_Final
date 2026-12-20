"""Commanded vs measured motion: keyboard demos, real autonomous flights, calibrated sim.

python motion_gap.py <FinalProject dir> <out dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
GRID = 0.01


# ----------------------------------------------------------------------------- loading

def demo_segments(trials):
    segs = []
    for t in trials:
        d = ROOT / "il_dataset" / t
        log = json.loads((d / "data_log.json").read_text())
        ts = np.array([e["timestamp"] for e in log])
        u = np.array([e["action"][:2] for e in log], float)
        st = {k: np.array([e["state"][k] for e in log]) for k in ("vx", "vy", "yaw", "y", "roll", "pitch")}
        yaw = np.radians(st["yaw"])
        vb = np.stack([np.cos(yaw) * st["vx"] + np.sin(yaw) * st["vy"],
                       -np.sin(yaw) * st["vx"] + np.cos(yaw) * st["vy"]], 1)
        # command k applies from ts[k]; measurement k at ts[k]
        segs.append(dict(name=t, t_cmd=ts, u=u, t_meas=ts, v=vb, y=st["y"], roll=st["roll"], pitch=st["pitch"]))
    return segs


def real_segments(runs):
    segs = []
    for r in runs:
        d = ROOT / "runs" / "real" / "pole-flow" / r
        if not (d / "decisions.jsonl").exists():
            continue
        dec = [json.loads(l) for l in (d / "decisions.jsonl").read_text().splitlines() if l.strip()]
        tel = [json.loads(l) for l in (d / "telemetry.jsonl").read_text().splitlines() if l.strip()]
        ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
        dec = [e for e in dec if e.get("phase") == "steering"]
        if len(dec) < 40:
            continue
        t0 = dec[0]["sent_s"]
        end = next((e["t_s"] for e in ev if e["event"] == "navigation_end"), dec[-1]["sent_s"])
        t_cmd = np.array([e["sent_s"] for e in dec])
        u = np.array([e["policy_action"][:2] for e in dec], float)
        tt = np.array([e["t_s"] for e in tel])
        keep = (tt >= t0 - 0.3) & (tt <= end)
        tel = [e for e, k in zip(tel, keep) if k]
        tt = tt[keep]
        vw = np.array([e["velocity_world_mps"] for e in tel])
        yaw = np.radians([e["yaw_deg"] for e in tel])
        vb = np.stack([np.cos(yaw) * vw[:, 0] + np.sin(yaw) * vw[:, 1],
                       -np.sin(yaw) * vw[:, 0] + np.cos(yaw) * vw[:, 1]], 1)
        y = np.array([e["position_m"][1] for e in tel])
        cfg = json.loads((d / "policy_config.json").read_text()) if (d / "policy_config.json").exists() else {}
        segs.append(dict(name=r, t_cmd=t_cmd, u=u, t_meas=tt, v=vb, y=y, cfg=cfg,
                         dt_dec=np.diff(t_cmd), lat=np.array([e["capture_to_dispatch_s"] for e in dec])))
    return segs


# ----------------------------------------------------------------------------- model fit

def zoh(seg, axis):
    """Command on a GRID-spaced time base starting at the first measurement, plus measurement indices."""
    t0 = min(seg["t_cmd"][0], seg["t_meas"][0])
    t1 = seg["t_meas"][-1]
    grid = np.arange(t0, t1 + GRID, GRID)
    idx = np.searchsorted(seg["t_cmd"], grid, side="right") - 1
    u = np.where(idx >= 0, seg["u"][np.clip(idx, 0, None), axis], 0.0)
    m = np.clip(np.round((seg["t_meas"] - t0) / GRID).astype(int), 0, len(grid) - 1)
    return u, m


def simulate(u, v0, gains, taus, delays, wn=None, zeta=None):
    """Vectorised over parameter sets. first-order if wn is None else second-order."""
    n = len(u)
    P = len(gains)
    v = np.full(P, v0, float)
    a = np.zeros(P)
    out = np.empty((n, P))
    upad = np.concatenate([np.full(int(delays.max()) + 1, u[0]), u])
    off = int(delays.max()) + 1
    for k in range(n):
        out[k] = v
        ud = gains * upad[off + k - delays]
        if wn is None:
            v = v + (1 - np.exp(-GRID / taus)) * (ud - v)
        else:
            acc = wn ** 2 * (ud - v) - 2 * zeta * wn * a
            a = a + GRID * acc
            v = v + GRID * a
    return out


def fit(segs, axis, order=1):
    gains = np.arange(0.6, 1.41, 0.04)
    delays = np.arange(0, 41, 2)            # x10 ms
    if order == 1:
        taus = np.array([.03, .05, .075, .1, .125, .15, .2, .25, .3, .4, .5])
        G, T, D = np.meshgrid(gains, taus, delays, indexing="ij")
        params = dict(gains=G.ravel(), taus=T.ravel(), delays=D.ravel())
    else:
        wns = np.array([4, 6, 8, 10, 12, 15, 20, 25, 30.])
        zetas = np.array([.3, .4, .5, .6, .7, .85, 1.0, 1.3])
        G, W, Z, D = np.meshgrid(gains, wns, zetas, delays, indexing="ij")
        params = dict(gains=G.ravel(), taus=np.ones(G.size), delays=D.ravel(), wn=W.ravel(), zeta=Z.ravel())
    sse = np.zeros(params["gains"].size)
    cnt = 0
    for s in segs:
        u, m = zoh(s, axis)
        out = simulate(u, s["v"][0, axis], **params)
        err = out[m] - s["v"][:, axis][:, None]
        sse += (err ** 2).sum(0)
        cnt += len(m)
    b = int(np.argmin(sse))
    res = {k: float(v[b]) for k, v in params.items()}
    res["delays"] *= GRID
    res["rmse"] = float(np.sqrt(sse[b] / cnt))
    # rmse of "zero model" for scale
    return res


def predict(seg, axis, p, order=1):
    u, m = zoh(seg, axis)
    kw = dict(gains=np.array([p["gains"]]), taus=np.array([p.get("taus", 1)]),
              delays=np.array([int(round(p["delays"] / GRID))]))
    if order == 2:
        kw.update(wn=np.array([p["wn"]]), zeta=np.array([p["zeta"]]))
    return simulate(u, seg["v"][0, axis], **kw)[m, 0]


# ----------------------------------------------------------------------------- metrics

def metrics(seg, p1=None):
    t, v, y = seg["t_meas"], seg["v"], seg["y"]
    dt = np.median(np.diff(t))
    dur = t[-1] - t[0]
    vy = v[:, 1]
    acc = np.gradient(vy, t)
    hp = vy - np.convolve(vy, np.ones(int(round(1 / dt))) / round(1 / dt), mode="same")
    # sign reversals of measured lateral velocity with 3 cm/s deadband
    s = np.sign(np.where(np.abs(vy) > 0.03, vy, 0))
    s = s[s != 0]
    rev_meas = np.count_nonzero(np.diff(s)) / dur
    cu = seg["u"][:, 1]
    cs = np.sign(cu)
    cs = cs[cs != 0]
    rev_cmd = np.count_nonzero(np.diff(cs)) / (seg["t_cmd"][-1] - seg["t_cmd"][0])
    dcmd = np.mean(np.abs(np.diff(cu)) > 1e-3)
    out = dict(name=seg["name"], dur_s=round(dur, 1), rate_hz=round(1 / dt, 1),
               cmd_rate_hz=round(1 / np.median(np.diff(seg["t_cmd"])), 1),
               vy_std=np.std(vy), lat_acc_rms=np.sqrt(np.mean(acc ** 2)), vy_hp_std=np.std(hp),
               rev_meas_per_s=rev_meas, rev_cmd_per_s=rev_cmd, cmd_change_frac=dcmd,
               mean_vx=np.mean(v[:, 0]))
    if p1 is not None:
        pred = predict(seg, 1, p1)
        r = vy - pred
        out["resid_std"] = np.std(r)
        # dominant residual frequency
        f = np.fft.rfftfreq(len(r), dt)
        P = np.abs(np.fft.rfft(r - r.mean())) ** 2
        band = (f > 0.2)
        out["resid_peak_hz"] = float(f[band][np.argmax(P[band])])
    return out


def step_responses(segs, axis=1, thresh=0.15, window=(-0.3, 1.2)):
    """Average measured response to a lateral command step, normalised by the step size."""
    tt = np.arange(window[0], window[1], 0.02)
    curves = []
    for s in segs:
        u = s["u"][:, axis]
        for k in range(1, len(u)):
            du = u[k] - u[k - 1]
            if abs(du) < thresh:
                continue
            tk = s["t_cmd"][k]
            # require the command to hold for 0.6 s after the step
            hold = (s["t_cmd"] > tk) & (s["t_cmd"] < tk + 0.6)
            if np.any(np.abs(u[hold] - u[k]) > 0.02):
                continue
            tm = s["t_meas"] - tk
            if tm[0] > window[0] or tm[-1] < window[1]:
                continue
            vm = np.interp(tt, tm, s["v"][:, axis])
            base = np.interp(0, tm, s["v"][:, axis])
            curves.append((vm - base) / du)
    return tt, np.array(curves)


def main():
    demo_names = sorted(p.name for p in (ROOT / "il_dataset").glob("trial_*"))
    quarantine = json.loads((ROOT / "il_dataset" / "quarantine.json").read_text()) if (ROOT / "il_dataset" / "quarantine.json").exists() else {}
    demo20 = [f"trial_{i:02d}" for i in range(39, 69)]
    demo_new = [n for n in demo_names if n not in demo20 and not n.startswith("trial_0") and int(n.split("_")[1]) >= 69]
    real_names = [f"run_{i:02d}" for i in range(1, 30)]
    D20 = demo_segments(demo20)
    DN = demo_segments(demo_new)
    R = real_segments(real_names)
    RR = [s for s in R if s["cfg"].get("rule_only")]
    RL = [s for s in R if not s["cfg"].get("rule_only")]
    print(f"demos 20Hz {len(D20)}, newer demos {len(DN)}, real {len(R)} (rule {len(RR)}, learned {len(RL)})")

    report = dict()
    for label, segs in (("demo_39_68", D20), ("demo_69plus", DN), ("real_all", R), ("real_rule_cbf", RR), ("real_learned", RL)):
        if not segs:
            continue
        fits = {}
        for ax, axn in ((0, "forward"), (1, "lateral")):
            f1 = fit(segs, ax, 1)
            f2 = fit(segs, ax, 2)
            fits[axn] = dict(first=f1, second=f2)
            print(label, axn, "1st", {k: round(v, 3) for k, v in f1.items()}, "| 2nd", {k: round(v, 3) for k, v in f2.items()}, flush=True)
        report[label] = fits

    # metrics with each group's own lateral first-order fit, plus the sim's model
    simp = dict(gains=0.98, taus=0.1, delays=3 / 17.7)
    rows = []
    for label, segs in (("demo_39_68", D20), ("demo_69plus", DN), ("real_rule_cbf", RR), ("real_learned", RL)):
        for s in segs:
            m = metrics(s, simp)
            m["group"] = label
            rows.append(m)
    report["metrics"] = rows
    # step responses
    steps = {}
    for label, segs in (("demo", D20 + DN), ("real", R)):
        tt, c = step_responses(segs)
        steps[label] = dict(t=tt.tolist(), mean=c.mean(0).tolist() if len(c) else [], n=len(c),
                            p25=np.percentile(c, 25, 0).tolist() if len(c) else [],
                            p75=np.percentile(c, 75, 0).tolist() if len(c) else [])
        print("steps", label, len(c))
    report["steps"] = steps
    # timing of real decisions
    dts = np.concatenate([s["dt_dec"] for s in R])
    lat = np.concatenate([s["lat"] for s in R])
    report["real_timing"] = dict(dec_dt_median=float(np.median(dts)), dec_dt_p90=float(np.percentile(dts, 90)),
                                 dec_dt_p99=float(np.percentile(dts, 99)), capture_to_dispatch_median=float(np.median(lat)),
                                 capture_to_dispatch_p90=float(np.percentile(lat, 90)))
    print(report["real_timing"])
    (OUT / "motion_gap.json").write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
