"""End-to-end dry run of `python -m sim_training.live_v2 live ...` on a recorded trial.

player.main parses the real flags and builds the real policy stack (LivePoleFlow -> SafePolicy -> rule/model),
live() opens the real FlightLog. Replaced: player.fly (radio + camera) by a driver that feeds recorded frames,
padded to the 480-row camera frame, at 20 Hz; the live window by an in-process stub; exit_when_done by a no-op.
cv2.VideoCapture, player.camera_commands, cflib and the window subprocess all raise if anything reaches them.

    python dryrun_live_v2.py OUT_DIR TRIAL [launcher args...]
"""
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(r"d:\My Projects\ROB345_Final\FinalProject")
sys.path.insert(0, str(ROOT))
sys.modules["cflib"] = None                    # `import cflib...` now raises ImportError


def forbidden(what):
    def _raise(*a, **k):
        raise RuntimeError(f"dry run reached {what}")
    return _raise


def recorded(trial):
    d = ROOT / "il_dataset" / f"trial_{trial:02d}"
    log = json.loads((d / "data_log.json").read_text())
    for i, e in enumerate(log):
        img = cv2.imread(str(d / e["image_path"]))
        if img is None:
            continue
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[480 - img.shape[0]:] = img
        yield i, frame, e


class ViewStub:
    instances = []

    def __init__(self, config):
        self.config, self.snapshots = config, []
        ViewStub.instances.append(self)

    def show(self, snapshot):
        self.snapshots.append(snapshot)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def main():
    out, trial, launcher_args = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
    import sim_training.live_v2 as L
    import player
    import live_view
    captured_feats = []
    state = {"i": None}

    def fake_fly(args, policy, evaluation, view=None):
        show = player.decision_view(view, policy)
        safe = policy.policy
        inner = safe.policy
        rule = getattr(inner, "rule", inner)
        decide = rule.decide
        rule.decide = lambda f, y: (captured_feats.append((state["i"], f.copy())), decide(f, y))[1]
        print(f"dry run: camera {args.camera} (never opened), group {args.group} (no radio), "
              f"stack {type(policy).__name__} -> {type(safe).__name__} -> {type(inner).__name__}, "
              f"SafePolicy.mask_fn = {safe.mask_fn.__name__}")
        t0 = time.perf_counter()
        for k, (i, frame, e) in enumerate(recorded(trial)):
            s = e["state"]
            policy.observe_xy(s["x"], s["y"])
            evaluation.pose(time.perf_counter(), int(e["timestamp"] * 1000), [s["x"], s["y"], s["z"]],
                            [s["vx"], s["vy"]], s["yaw"])
            if k == 10:
                policy.begin()
                evaluation.begin(s["x"])
            state["i"] = i
            captured = time.perf_counter()
            cmd = tuple(float(v) for v in policy.plan_frame(frame)[0])
            decided = time.perf_counter()
            jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
            evaluation.sent(captured, decided, cmd, jpeg)
            show(captured, decided, frame, jpeg, cmd)
            time.sleep(max(0.0, t0 + (k + 1) / 20 - time.perf_counter()))
        evaluation.event("navigation_end", reason="dry_run_end")

    with patch("player.fly", fake_fly), patch("player.exit_when_done", lambda *a, **k: None), \
            patch("player.camera_commands", forbidden("camera_commands")), \
            patch("cv2.VideoCapture", forbidden("cv2.VideoCapture")), \
            patch("live_view.LiveView", ViewStub):
        L.main([*launcher_args, "--eval-out", str(out)])

    # what the policy acted on vs the reference: v2 = training features written by refeature.py,
    # v1 = the original mask on the live crop
    import augmentation.augment as A
    from pole_features import mask_features
    masker_name = L._active["masker"]
    train = ROOT / "sim_training/data/real_v2" / f"trial_{trial:02d}" / "pole_features.npy"
    if masker_name == "v2":
        ref = np.load(train)
    else:
        color = (ROOT / "il_dataset" / f"trial_{trial:02d}" / "masks" / "pole_color.txt").read_text().strip()
        frames = {i: f for i, f, _ in recorded(trial)}
        ref = {i: mask_features(L.V1(frames[i][110:], color)) for i, _ in captured_feats}
    diffs = [float(np.abs(f - ref[i]).max()) for i, f in captured_feats]
    run = sorted(out.glob("run_*"))[-1]
    view = ViewStub.instances[-1]
    canvas = live_view.draw(view.snapshots[-1], view.config, {})
    report = dict(masker=masker_name, active_mask_fn=A.pole_mask_hsv.__name__,
                  policy_steps=len(captured_feats), steps_equal_to_reference=sum(d == 0 for d in diffs),
                  max_abs_diff=max(diffs), reference=str(train) if masker_name == "v2" else "original mask on the crop",
                  run_dir=str(run), run_files=sorted(p.name for p in run.iterdir()),
                  masker_json=json.loads((run / "masker.json").read_text()) if (run / "masker.json").exists() else None,
                  decisions=sum(1 for _ in open(run / "decisions.jsonl")),
                  trace_steps=sum(1 for _ in open(run / "policy_trace.jsonl")),
                  view_snapshots=len(view.snapshots), view_title=view.config["title"], drawn=list(canvas.shape),
                  window_tint_fn=live_view.pole_mask_hsv.__name__)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
