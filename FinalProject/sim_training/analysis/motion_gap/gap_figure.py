"""Sim-trace metrics + figure. python gap_figure.py <FinalProject> <gap dir> <out png>"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT, GAP, PNG = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(Path(__file__).parent))
import motion_gap as mg  # noqa: E402  (reuse metrics / loaders)
mg.ROOT = ROOT

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BAD_RUNS = {"run_01", "run_11", "run_12"}     # estimator glitch / never took off


def sim_metrics(tr):
    t = np.array(tr["t"]); x = np.array(tr["x"]); y = np.array(tr["y"]); u = np.array(tr["cmd"])
    n = min(len(t), len(u)) - 1
    v = np.stack([np.diff(x), np.diff(y)], 1)[:n] / np.diff(t)[:n, None]
    seg = dict(name=f"{tr['layout']}-{tr['seed']}", t_cmd=t[:n], u=u[:n], t_meas=t[:n], v=v, y=y[:n])
    m = mg.metrics(seg)
    m.update(group=tr["tag"], outcome=tr["outcome"])
    return m, seg


def main():
    rep = json.loads((GAP / "motion_gap.json").read_text(encoding="utf-8"))
    rows = [r for r in rep["metrics"] if r["name"] not in BAD_RUNS]
    traces = json.loads((GAP / "sim_traces.json").read_text(encoding="utf-8"))
    simsegs = {}
    for tr in traces:
        m, seg = sim_metrics(tr)
        rows.append(m)
        simsegs.setdefault(tr["tag"], []).append(seg)
    keys = ["cmd_rate_hz", "rev_cmd_per_s", "rev_meas_per_s", "cmd_change_frac", "vy_hp_std", "vy_std", "mean_vx"]
    groups = ["demo_39_68", "demo_69plus", "real_rule_cbf", "sim_rule_cbf", "real_learned", "sim_learned"]
    table = {}
    for g in groups:
        rs = [r for r in rows if r["group"] == g]
        table[g] = {k: float(np.median([r[k] for r in rs])) for k in keys}
        table[g]["n"] = len(rs)
    (GAP / "group_table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1.1, 1.2, 1.5]))

    # A: lateral step response (clean steps: command steady 0.4 s before and 1.2 s after)
    s2 = json.loads((GAP / "steps2.json").read_text(encoding="utf-8"))
    t = np.array(s2["t"]); d = s2["demo"]
    a = ax[0]
    a.fill_between(t, d["meas"]["p25"], d["meas"]["p75"], color=BLUE, alpha=.15, lw=0)
    a.plot(t, d["meas"]["mean"], color=BLUE, lw=2, label=f"real drone (demos, n={d['n']} steps): peak {d['meas']['peak']:.0%}")
    a.plot(t, d["sim"]["mean"], color=ORANGE, lw=2, label=f"current sim model: peak {d['sim']['peak']:.0%}")
    a.plot(t, d["fit2"]["mean"], color=AQUA, lw=2, ls="--", label=f"2nd-order fit (ζ 0.5, 1 Hz): peak {d['fit2']['peak']:.0%}")
    a.axhline(1, color=INK2, lw=.8, ls=":", zorder=0)
    a.set_xlabel("time after a sideways command step (s)")
    a.set_ylabel("velocity / commanded step")
    a.set_title("A  Response to one sideways command", loc="left", color=INK, fontsize=11)
    a.legend(frameon=False, fontsize=8, loc="lower right")
    a.grid(axis="y", color=GRID, lw=.6)

    # B: reversal rates
    b = ax[1]
    labels = ["demos\n39-68", "demos\n69+", "real\nrule+CBF", "sim\nrule+CBF", "real\nlearned", "sim\nlearned"]
    x = np.arange(len(groups))
    w = .38
    cmd = [table[g]["rev_cmd_per_s"] for g in groups]
    meas = [table[g]["rev_meas_per_s"] for g in groups]
    b.bar(x - w / 2 - .01, cmd, w, color=BLUE, label="command flips left/right", edgecolor="white", linewidth=1)
    b.bar(x + w / 2 + .01, meas, w, color=ORANGE, label="drone's actual motion flips", edgecolor="white", linewidth=1)
    for xi, c in zip(x, cmd):
        b.text(xi - w / 2, c + .05, f"{c:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    b.set_xticks(x, labels, fontsize=8.5)
    b.set_ylabel("flips per second (median flight)")
    b.set_title("B  How often the sideways direction flips", loc="left", color=INK, fontsize=11)
    b.legend(frameon=False, fontsize=8, loc="upper left")
    b.grid(axis="y", color=GRID, lw=.6)

    # C: timeline, real learned run vs sim learned
    c = ax[2]
    R = mg.real_segments(["run_13"])[0]
    t0 = R["t_cmd"][0]
    c.step(R["t_cmd"] - t0, R["u"][:, 1], where="post", color=BLUE, lw=1.2, label="command (learned policy, real run 13)")
    c.plot(R["t_meas"] - t0, R["v"][:, 1], color=ORANGE, lw=2, label="measured sideways velocity (real)")
    S = simsegs["sim_learned"][0]
    c.plot(S["t_meas"] - S["t_meas"][0], S["v"][:, 1] - 0.5, color=AQUA, lw=2,
           label=f"sim sideways velocity, same policy ({S['name']}), shifted -0.5")
    c.set_xlim(0, 14)
    c.set_ylim(-1.05, 0.3)
    c.set_xlabel("time in flight (s)")
    c.set_ylabel("sideways velocity (m/s)")
    c.set_title("C  Learned policy: command chatter vs motion", loc="left", color=INK, fontsize=11)
    c.legend(frameon=False, fontsize=8, loc="lower right")
    c.grid(axis="y", color=GRID, lw=.6)
    fig.tight_layout()
    fig.savefig(PNG, dpi=130)
    print("saved", PNG)


if __name__ == "__main__":
    main()
