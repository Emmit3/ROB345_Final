"""Fly rule+CBF and the learned pole-flow policy in the calibrated sim and record per-step traces.

python sim_traces.py <FinalProject dir> <out json>
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)

import simulation  # noqa: E402
import safety_filter  # noqa: E402
from pole_flow import PoleFlowPolicy, SIM_POLE_RADIUS  # noqa: E402
from rule_policy import RulePolicy  # noqa: E402

TRACES = []


class Recorder:
    def __init__(self, inner, tag):
        self.inner, self.tag, self.clock, self.trace = inner, tag, None, None

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def reset(self, seed):
        self.trace = dict(tag=self.tag, seed=seed, t=[], x=[], y=[], cmd=[])
        TRACES.append(self.trace)
        if hasattr(self.inner, "reset"):
            self.inner.reset(seed)

    def set_clock(self, clock):
        self.clock = clock
        if hasattr(self.inner, "set_clock"):
            self.inner.set_clock(clock)

    def observe_state(self, x, y):
        self.trace["t"].append(self.clock())
        self.trace["x"].append(x)
        self.trace["y"].append(y)
        if hasattr(self.inner, "observe_state"):
            self.inner.observe_state(x, y)

    def plan_frame(self, frame, generator=None):
        a = self.inner.plan_frame(frame, generator=generator)
        self.trace["cmd"].append([float(a[0][0]), float(a[0][1])])
        return a


def run(policy, tag, layouts, episodes, seed):
    rec = Recorder(policy, tag)
    args = SimpleNamespace(realism="calibrated", calibration=ROOT / "sim_calibration", seed=seed,
                           layout=layouts, episodes=episodes, appearance="nominal", land_after_m=3.05,
                           seconds=25, video=False, video_dir=None, results=None,
                           checkpoint=Path("x/x.pt"))
    rep = simulation.run_simulation(args, rec)
    for tr, ep in zip([t for t in TRACES if t["tag"] == tag], rep["episodes"]):
        tr.update(layout=ep["layout"], outcome=ep["outcome"])


safety_filter.POLE_RADIUS = SIM_POLE_RADIUS
layouts = ["slalom", "center", "mirrored", "open"]
rule = safety_filter.SafePolicy(RulePolicy(color="blue"), color="blue", clearance=0.10, tracker="kf")
run(rule, "sim_rule_cbf", layouts, 2, 300)
learned = PoleFlowPolicy(ROOT / "checkpoints" / "pole-flow" / "model.pt", color="blue")
run(learned, "sim_learned", layouts, 2, 300)
Path(sys.argv[2]).write_text(json.dumps(TRACES))
print("saved", len(TRACES))
