"""Finish the sim-training experiment in one command; every step is skipped when its result exists, so it
can be stopped and rerun at any time.

    .venv/Scripts/python.exe -m sim_training.run_all            # everything
    .venv/Scripts/python.exe -m sim_training.run_all --summary  # only rebuild reports/summary.md

Steps: sim_v2 generation -> per seed: real-only, sim pretrain, sim-then-real fine-tune, co-train, gentle
fine-tune ->
ablation (sim_v1) -> closed-loop sim for expert, rule+CBF and every final checkpoint (+CBF 0.10) on the
same 100 courses -> reports/summary.md / summary.json (mean and spread over seeds).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = sys.executable
REAL = "sim_training/data/real_v2"
CK = HERE / "checkpoints"
REP = HERE / "reports"
LOGS = REP / "logs"
SEEDS = (0, 1, 2)
COURSES, COURSE_SEED = 100, 5000
ENV = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def run(name, args, done):
    if done.is_file():
        print(f"[skip] {name}", flush=True)
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"[run ] {name}: {' '.join(args)}", flush=True)
    with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
        r = subprocess.run([PY, "-u", "-m", *args], cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"[FAIL] {name} (exit {r.returncode}); see {LOGS / (name + '.log')}")
    if not done.is_file():
        raise SystemExit(f"[FAIL] {name} did not create {done}; see {LOGS / (name + '.log')}")


def train(mode, out, *extra):
    run(f"train_{out}", ["sim_training.train", mode, "--real", REAL, "--out", out, *extra], CK / out / "test.json")


def closed_loop(name, *args):
    run(f"closed_loop_{name}", ["sim_training.eval.closed_loop", *args, "--courses", str(COURSES),
                                "--seed", str(COURSE_SEED), "--workers", "6", "--name", name,
                                "--out", str(REP / f"closed_loop_{name}.json")], REP / f"closed_loop_{name}.json")


def summary():
    groups = {}
    for d in sorted(CK.iterdir()) if CK.exists() else []:
        if (d / "test.json").exists():
            base = d.name.rsplit("-s", 1)[0] if d.name.rsplit("-s", 1)[-1].isdigit() else d.name
            t = json.loads((d / "test.json").read_text())
            row = dict(val_dir=t["val_dir_when_pressed"], test_dir=t["test_dir_when_pressed"],
                       full_dodge=t["test_full_dodge"], val_mae=t["val_mae"])
            f = REP / f"closed_loop_{d.name}-cbf.json"
            if f.exists():
                s = json.loads(f.read_text())["summary"]
                rates = s["rates"]
                row.update(sim_crossing=rates["in_goal"] + rates["outside_goal"], sim_goal=rates["in_goal"],
                           sim_collision=rates["collision"], sim_timeout=rates["timeout"],
                           sim_flips=s["median_flips_per_s"])
            groups.setdefault(base, []).append(row)
    keys = ("test_dir", "val_mae", "sim_crossing", "sim_collision", "sim_timeout", "sim_goal", "sim_flips",
            "val_dir", "full_dodge")
    lines = ["# Sim training results", "",
             "Direction and full-dodge rates use the held-out real test flights. Action MAE uses real validation "
             "flights and is reported in m/s.", "",
             f"Closed-loop simulation uses {COURSES} courses from seed {COURSE_SEED}, with a 25 s navigation limit. "
             "The rule and learned policies use CBF 0.10. Forward completion (`sim_crossing`) counts every crossing "
             "of the 3.05 m line. A goal-box hit (`sim_goal`) also requires meeting the lateral tolerance. "
             "The table reports mean ± standard deviation across seeds (n).", "",
             "| recipe | n | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 2)]
    out = {}
    for base, rows in groups.items():
        cells, out[base] = [], {}
        for k in keys:
            v = [r[k] for r in rows if k in r]
            if v:
                mean, std = float(np.mean(v)), float(np.std(v))
                out[base][k] = dict(mean=mean, std=std, n=len(v))
                digits = 4 if k == "val_mae" else 3
                cells.append(f"{mean:.{digits}f} ± {std:.{digits}f}" if len(v) > 1 else f"{mean:.{digits}f}")
            else:
                cells.append("–")
        lines.append(f"| {base} | {len(rows)} | " + " | ".join(cells) + " |")
    for name in ("expert", "rule-cbf"):
        f = REP / f"closed_loop_{name}.json"
        if f.exists():
            s = json.loads(f.read_text())["summary"]
            rates = s["rates"]
            crossing = rates["in_goal"] + rates["outside_goal"]
            lines.append(f"\nBaseline `{name}` had {crossing:.0%} forward completion, {rates['collision']:.0%} collisions, "
                         f"{rates['timeout']:.0%} timeouts, {rates['in_goal']:.0%} goal-box hits and "
                         f"{s['median_flips_per_s']:.2f} flips/s.")
    (REP / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", action="store_true")
    p.add_argument("--no-closed-loop", action="store_true")
    args = p.parse_args()
    if not args.summary:
        run("generate_sim_v2", ["sim_training.generate", "--name", "sim_v2", "--flights", "2000", "--workers", "10",
                                "--seed", "200000", "--noise", "sim_training/scene/noise_v2.json"],
            HERE / "data" / "sim_v2" / "generation.json")
        for s in SEEDS:
            train("realonly", f"real-only-v2-s{s}", "--seed", str(s))
            train("pretrain", f"sim-pretrain-v2-s{s}", "--sim", "sim_v2", "--seed", str(s))
            train("finetune", f"sim-then-real-v2-s{s}", "--init", f"sim-pretrain-v2-s{s}", "--seed", str(s))
            train("cotrain", f"cotrain-v2-s{s}", "--sim", "sim_v2", "--real-frac", "0.3", "--seed", str(s))
            # sim_v1 finding: the default fine-tune (lr 3e-4, 30 epochs) made real test scores worse than sim-only
            train("finetune", f"sim-then-real-gentle-v2-s{s}", "--init", f"sim-pretrain-v2-s{s}", "--lr", "3e-5",
                  "--epochs", "5", "--seed", str(s))
        if (CK / "sim-pretrain-v1-s0" / "model.pt").exists():
            train("finetune", "sim-then-real-v1-s0", "--init", "sim-pretrain-v1-s0", "--seed", "0")
        if not args.no_closed_loop:
            closed_loop("expert", "--policy", "expert")
            closed_loop("rule-cbf", "--policy", "rule", "--cbf", "0.10")
            for d in sorted(CK.iterdir()):
                if (d / "model.pt").exists() and not d.name.startswith("real-only-orig") and not d.name.startswith("real-only-v1c"):
                    closed_loop(f"{d.name}-cbf", "--policy", "pole-flow", "--checkpoint", str(d / "model.pt"),
                                "--rules", "plain", "--cbf", "0.10")
    summary()


if __name__ == "__main__":
    main()
