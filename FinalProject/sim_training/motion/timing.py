"""Decision clock: when the policy sees a frame and when its command leaves, resampled from real logs.

profile "demo"        gaps between frames of the keyboard demos (trials 69+, recorded at ~17.7 Hz);
                      used to generate training data, because the model is trained on demo-rate history.
profile "autonomous"  gaps between decisions of the real closed-loop flights, plus their measured
                      image-to-command latency; used for closed-loop evaluation.

    python -m sim_training.motion.timing        # (re)builds timing.npz from il_dataset and runs/real
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BAD_RUNS = {"run_01", "run_11", "run_12"}


def build(out=HERE / "timing.npz"):
    demo = []
    for d in sorted((ROOT / "il_dataset").glob("trial_*")):
        num = d.name.split("_")[1]
        if not num.isdigit() or int(num) < 69:
            continue
        t = np.array([e["timestamp"] for e in json.loads((d / "data_log.json").read_text())])
        g = np.diff(t)
        demo.append(g[(g > 0.02) & (g < 0.2)])
    auto, lat = [], []
    for d in sorted((ROOT / "runs" / "real" / "pole-flow").glob("run_*")):
        f = d / "decisions.jsonl"
        if d.name in BAD_RUNS or not f.exists():
            continue
        dec = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        dec = [e for e in dec if e.get("phase") == "steering"]
        if len(dec) < 40:
            continue
        g = np.diff([e["sent_s"] for e in dec])
        auto.append(g[(g > 0.02) & (g < 0.3)])
        lat.append([e["capture_to_dispatch_s"] for e in dec])
    arrays = dict(demo_gaps=np.concatenate(demo), auto_gaps=np.concatenate(auto),
                  auto_latency=np.concatenate([np.array(x, float) for x in lat]))
    np.savez(out, **arrays)
    for k, v in arrays.items():
        print(f"{k}: n={len(v)} median {1000 * np.median(v):.1f} ms, p90 {1000 * np.percentile(v, 90):.1f} ms")
    return arrays


class DecisionClock:
    def __init__(self, profile, rng, path=HERE / "timing.npz"):
        if not Path(path).exists():
            build(path)
        z = np.load(path)
        self.rng = rng
        self.gaps = z["demo_gaps"] if profile == "demo" else z["auto_gaps"]
        self.latency = None if profile == "demo" else z["auto_latency"]

    def next_gap(self):
        return float(self.rng.choice(self.gaps))

    def next_latency(self):
        return 0.0 if self.latency is None else float(self.rng.choice(self.latency))


if __name__ == "__main__":
    build()
