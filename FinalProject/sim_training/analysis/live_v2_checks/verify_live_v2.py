"""Offline check of sim_training/live_v2.py: recorded frames -> 480-row live frames -> patched live policies.
No camera, no radio. Run from FinalProject with the venv python."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"d:\My Projects\ROB345_Final\FinalProject")
sys.path.insert(0, str(ROOT))

import sim_training.live_v2 as L                       # noqa: E402
from sim_training.scene.masker import pole_mask_v2     # noqa: E402
from pole_features import mask_features                # noqa: E402

BEST = {k: json.loads((ROOT / "sim_training/reports/masker_tune.json").read_text())["best"][k]
        for k in ("s_drop", "v_drop", "hue_widen", "grow_iters")}
PAD = {"blue": (255, 0, 0), "red": (0, 0, 255)}         # pole-coloured padding: a missed crop would show
TRIALS = [int(t) for t in sys.argv[1:]] or [45, 100, 39, 70, 92]


def frames(t):
    d = ROOT / "il_dataset" / f"trial_{t:02d}"
    meta = json.loads((d / "metadata.json").read_text())
    crop = int(meta["crop_top"])
    color = (d / "masks" / "pole_color.txt").read_text().strip()
    log = json.loads((d / "data_log.json").read_text())
    for i, e in enumerate(log):
        img = cv2.imread(str(d / e["image_path"]))
        if img is None:
            yield i, None, None, color, crop, e
            continue
        frame = np.empty((480, 640, 3), np.uint8)
        frame[:] = PAD[color]
        frame[480 - img.shape[0]:] = img               # rows 0..crop-1 never reached the recorder
        yield i, frame, img[max(0, 110 - crop):], color, crop, e


def build(model, color, cbf=0.10):
    from pole_flow import build_pole_policy
    policy, inner = build_pole_policy(model, "plain", cbf, color, "kf", device="cpu")
    cap = {}
    rule = inner if model == "rule" else inner.rule
    decide = rule.decide
    rule.decide = lambda feat, y: (cap.__setitem__("feat", feat.copy()), decide(feat, y))[1]
    upd = policy.map.update
    policy.map.update = lambda m, *a, **k: (cap.__setitem__("cbf_mask", m.copy()), upd(m, *a, **k))[1]
    if model != "rule" and inner.tracker is not None:
        def tracker_reset_hook():
            tu = inner.tracker.update
            inner.tracker.update = lambda m, *a, **k: (cap.__setitem__("map_mask", m.copy()), tu(m, *a, **k))[1]
        cap["hook"] = tracker_reset_hook
        tracker_reset_hook()
    return policy, inner, cap


def run(masker_name):
    patched = L.install(masker_name)
    import augmentation.augment as A
    print(f"\n=== masker {masker_name}: patched {patched}")
    total = dict(frames=0, feat_eq=0, cbf_mask_eq=0, map_feat_eq=0, map_mask_eq=0, real_v2_eq=0, real_v2_n=0,
                 v1_v2_feat_differ=0)
    maxdiff = dict(feat=0.0, map_feat=0.0, real_v2=0.0)
    for t in TRIALS:
        color = (ROOT / "il_dataset" / f"trial_{t:02d}" / "masks" / "pole_color.txt").read_text().strip()
        rule_pol, _, cap_r = build("rule", color)
        map_pol, map_inner, cap_m = build(str(ROOT / "checkpoints/pole-flow-extra-data-map/model.pt"), color)
        assert rule_pol.mask_fn is A.pole_mask_hsv, "SafePolicy.mask_fn is not the active masker"
        real_v2 = ROOT / "sim_training/data/real_v2" / f"trial_{t:02d}" / "pole_features.npy"
        rv2 = np.load(real_v2) if real_v2.exists() else None
        n = eq = 0
        for i, frame, crop_img, color, crop, e in frames(t):
            if frame is None:
                continue
            if masker_name == "v2":
                ref_mask = pole_mask_v2(crop_img, color, **BEST)
            else:
                ref_mask = L.V1(crop_img, color)
            ref = mask_features(ref_mask)
            other = mask_features(L.V1(crop_img, color) if masker_name == "v2" else pole_mask_v2(crop_img, color, **BEST))
            total["v1_v2_feat_differ"] += int(not np.array_equal(ref, other))
            x, y = e["state"]["x"], e["state"]["y"]
            for pol in (rule_pol, map_pol):
                pol.observe_state(x, y)
            rule_pol.plan_frame(frame)
            map_pol.plan_frame(frame)
            f_rule = cap_r["feat"]
            total["feat_eq"] += int(np.array_equal(f_rule, ref))
            maxdiff["feat"] = max(maxdiff["feat"], float(np.abs(f_rule - ref).max()))
            total["cbf_mask_eq"] += int(np.array_equal(cap_r["cbf_mask"], ref_mask) and
                                        np.array_equal(cap_m["cbf_mask"], ref_mask))
            total["map_feat_eq"] += int(np.array_equal(cap_m["feat"], ref))
            maxdiff["map_feat"] = max(maxdiff["map_feat"], float(np.abs(cap_m["feat"] - ref).max()))
            total["map_mask_eq"] += int(np.array_equal(cap_m["map_mask"], ref_mask))
            if rv2 is not None and masker_name == "v2":
                total["real_v2_n"] += 1
                d = float(np.abs(rv2[i] - f_rule).max())
                total["real_v2_eq"] += int(d == 0.0)
                maxdiff["real_v2"] = max(maxdiff["real_v2"], d)
            n += 1
        total["frames"] += n
        print(f"trial {t:3d} {color:4s} stored crop {crop}: {n} frames"
              + ("" if rv2 is not None else "  (no real_v2 features yet)"))
    print(json.dumps(dict(total=total, max_abs_diff=maxdiff), indent=1))
    L.uninstall()


if __name__ == "__main__":
    run("v2")
    run("v1")
