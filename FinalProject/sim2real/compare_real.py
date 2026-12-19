"""Offline check of both sim-trained policies on the REAL recorded flights.

Neither policy has seen a real frame. For every logged frame we build each policy's input
from real data and compare its command with the pilot's:
  depth policy: Depth Anything V2 Metric-Indoor-Small on the real frame -> 32-ray scan
                (10th percentile of depth within +-30 rows of the horizon, one column per
                bearing assuming the sim camera's 96 deg horizontal field of view; the real
                lens is not calibrated) -> the same scale-free feature as in training.
  RGB policy:   the real frame, cropped at 110 rows, resized to 74x128.
  both:         Flow-deck x, y, vx, vy relative to the first frame, the last 6 logged
                commands, and a video-dropout flag from a crude detector (very dark, or
                very high pixel-to-pixel noise), during which the last good input is held.

The pilot is not ground truth: the policies were trained for a different reward and may
fly a different line. The most telling number is whether the policy steers to the same
side as the pilot on frames where the pilot is steering.

Run (palisades): CUDA_VISIBLE_DEVICES=1 .venv/bin/python sim2real/compare_real.py \
    --depth runs/smw-depth/ckpt_03000.pt --rgb runs/rgb-student/student_9.pt
"""

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import render as Rn  # noqa: E402
import sim as S  # noqa: E402
from depth_check import Depth  # noqa: E402
from distill_rgb import Student  # noqa: E402
from train_smw import Policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CROP = 110
HORIZON = 240 - CROP


def dropout_score(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return g.mean(), np.abs(g - cv2.blur(g, (5, 5))).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=Path, required=True)
    ap.add_argument("--rgb", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "sim2real" / "compare_real.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    depth_pol = Policy().to(dev).eval()
    depth_pol.load_state_dict(torch.load(args.depth, map_location=dev)["policy"])
    rgb_pol = Student().to(dev).eval()
    rgb_pol.load_state_dict(torch.load(args.rgb, map_location=dev)["student"])
    depth = Depth("metric", "cuda")
    f = 320 / math.tan(S.CAMERA_HFOV / 2)
    cols = np.clip(np.round(320 - f * np.tan(C.BEARINGS.numpy())).astype(int), 0, 639)

    rows = []
    trials = sorted(glob.glob(str(ROOT / "il_dataset/trial_*/data_log.json")))
    # Detector thresholds from the whole dataset: darkest 1% or noisiest 2% of frames.
    stats = []
    for fpath in trials:
        log = json.load(open(fpath))
        for e in log:
            im = cv2.imread(str(Path(fpath).parent / e["image_path"]), cv2.IMREAD_REDUCED_COLOR_4)
            stats.append(dropout_score(im[..., ::-1]))
    stats = np.array(stats)
    dark_thr, noise_thr = np.percentile(stats[:, 0], 1), np.percentile(stats[:, 1], 98)

    for fpath in trials:
        tdir = Path(fpath).parent
        rec_crop = json.load(open(tdir / "metadata.json")).get("crop_top", 80)
        log = json.load(open(fpath))
        x0, y0 = log[0]["state"]["x"], log[0]["state"]["y"]
        imgs = [cv2.cvtColor(cv2.imread(str(tdir / e["image_path"]))[CROP - rec_crop:], cv2.COLOR_BGR2RGB) for e in log]
        flags = []
        for im in imgs:
            m, n = dropout_score(cv2.resize(im, (160, 92)))
            flags.append(m < dark_thr or n > noise_thr)
        feats, rgbs = [], []
        for i in range(0, len(imgs), 64):
            d = depth(imgs[i:i + 64])
            band = d[:, max(HORIZON - 30, 0):HORIZON + 30]
            scan = np.percentile(band, 10, axis=1)[:, cols]                       # (b, 32)
            feats.append(C.scan_feature(torch.tensor(scan, device=dev).clamp(0.05, C.MAX_RANGE),
                                        torch.ones(len(scan), device=dev)))
            rgbs += [cv2.resize(im, (Rn.IMG_W, Rn.IMG_H), interpolation=cv2.INTER_AREA) for im in imgs[i:i + 64]]
        feats = torch.cat(feats)
        hist = np.zeros((C.HIST_OBS, 2))
        last_f, last_img = feats[0], rgbs[0]
        for k, e in enumerate(log):
            st = e["state"]
            out = flags[k]
            feat = last_f if out else feats[k]
            img = last_img if out else rgbs[k]
            last_f, last_img = feat, img
            prop = torch.tensor(np.concatenate([[float(out)], [(st["x"] - x0) / 2.5, (st["y"] - y0) / 0.5],
                                                [st["vx"] / 0.3, st["vy"] / 0.3], hist.reshape(-1) / 0.3]),
                                dtype=torch.float32, device=dev)[None]
            with torch.no_grad():
                a_d = depth_pol(torch.cat([feat[None], prop], -1))[0].cpu().numpy()
                a_r = rgb_pol(torch.from_numpy(img)[None].to(dev), prop)[0].cpu().numpy()
            pilot = np.array(e["action"][:2])
            rows.append(dict(trial=tdir.name, dropout=bool(out), pilot=pilot.tolist(), depth=a_d.tolist(), rgb=a_r.tolist(),
                             x=st["x"] - x0))
            hist = np.concatenate([hist[1:], pilot[None]])

    P = np.array([r["pilot"] for r in rows])
    rep = dict(frames=len(rows), dropout_frames=int(sum(r["dropout"] for r in rows)))
    turning = np.abs(P[:, 1]) > 0.05
    for name in ("depth", "rgb"):
        A = np.array([r[name] for r in rows])
        rep[name] = dict(
            vx_mae=float(np.abs(A[:, 0] - P[:, 0]).mean()),
            vy_mae=float(np.abs(A[:, 1] - P[:, 1]).mean()),
            turning_frames=int(turning.sum()),
            same_side_when_pilot_turns=float((np.sign(A[turning, 1]) == np.sign(P[turning, 1])).mean()),
            mean_abs_vy_when_pilot_turns=float(np.abs(A[turning, 1]).mean()),
            mean_abs_vy_when_pilot_straight=float(np.abs(A[~turning, 1]).mean()),
        )
    # Turn onsets: the pilot starts steering at frame i after 6 frames without steering, so the
    # command history the policy sees holds no hint of the turn. Here the policy can only
    # agree with the pilot through what it sees (or the Flow-deck state), not by copying.
    trial = [r["trial"] for r in rows]
    onset = [i for i in range(6, len(rows)) if abs(P[i, 1]) > 0.05 and trial[i - 6] == trial[i]
             and np.all(np.abs(P[i - 6:i, 1]) < 0.05)]
    rep["onset_frames"] = len(onset)
    for name in ("depth", "rgb"):
        A = np.array([r[name] for r in rows])
        o = np.array(onset)
        rep[name]["onset_same_side"] = float((np.sign(A[o, 1]) == np.sign(P[o, 1])).mean())
        rep[name]["onset_same_side_and_steering"] = float(((np.sign(A[o, 1]) == np.sign(P[o, 1])) & (np.abs(A[o, 1]) > 0.03)).mean())
        rep[name]["onset_mean_abs_vy"] = float(np.abs(A[o, 1]).mean())
    # Agreement between the two policies, independent of the pilot.
    D, R = np.array([r["depth"] for r in rows]), np.array([r["rgb"] for r in rows])
    rep["depth_vs_rgb_vy_mae"] = float(np.abs(D[:, 1] - R[:, 1]).mean())
    args.out.write_text(json.dumps(rep, indent=2))
    (args.out.with_suffix(".rows.json")).write_text(json.dumps(rows))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
