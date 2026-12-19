"""Does Depth Anything V2 give a usable depth scan on the REAL drone camera?

Three checks on the logged flights (il_dataset), for the relative and the metric-indoor
Small models:
  1. Scale (metric model only): while the drone flies straight forward, the distance to
     what is straight ahead should shrink by exactly as much as the drone moved
     (from the Flow-deck x estimate). ratio = -(change in depth ahead) / (change in x);
     1.0 means correct metric scale. Median over many frame pairs (object switches are
     outliers; the median ignores them).
  2. Robustness: the same frames darkened (x0.35 brightness, gamma) and hue-rotated
     (stand-in for different-colored poles). How much does the scan move?
  3. Montage: RGB | depth | 1-D scan for sampled, darkest and brightest frames.

The 1-D scan: for each image column, the 10th percentile of depth within +-30 rows of
the horizon (camera assumed level, horizon at row 240 of the uncropped 480-row frame).

Run (palisades): CUDA_VISIBLE_DEVICES=0 .venv/bin/python sim2real/depth_check.py
"""

import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sim2real" / "depth_check"
MODELS = {
    "relative": "depth-anything/Depth-Anything-V2-Small-hf",
    "metric": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
}
HORIZON_ROW = 240
BAND = 30
STRIDE = 2                     # use every 2nd frame


def load_frames():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "il_dataset/trial_*/data_log.json"))):
        trial = Path(f).parent
        crop = json.load(open(trial / "metadata.json")).get("crop_top", 80)
        log = json.load(open(f))
        for i, e in enumerate(log[::STRIDE]):
            rows.append(dict(trial=trial.name, crop=CROP, recorded_crop=crop, path=str(trial / e["image_path"]),
                             t=e["timestamp"], x=e["state"]["x"], y=e["state"]["y"],
                             vx=e["state"]["vx"], vy=e["state"]["vy"], yaw=e["state"]["yaw"],
                             cmd=e["action"][:2]))
    return rows


def darken(rgb):
    return (255 * ((rgb / 255.0) ** 1.6) * 0.35).astype(np.uint8)


def hue_shift(rgb, deg=90):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(int) + deg // 2) % 180      # OpenCV hue is 0..179
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


class Depth:
    def __init__(self, name, device):
        self.proc = AutoImageProcessor.from_pretrained(MODELS[name])
        self.net = AutoModelForDepthEstimation.from_pretrained(MODELS[name]).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, rgbs):
        inp = self.proc(images=list(rgbs), return_tensors="pt").to(self.device)
        pred = self.net(**inp).predicted_depth                               # (N, h, w)
        h, w = rgbs[0].shape[:2]
        return torch.nn.functional.interpolate(pred[:, None], size=(h, w), mode="bilinear")[:, 0].cpu().numpy()


def scan(depth, crop):
    r = HORIZON_ROW - crop
    band = depth[max(r - BAND, 0): r + BAND]
    return np.percentile(band, 10, axis=0)


CROP = 110                     # crop every frame to the largest recorded crop, like dataloader.py


def read(f):
    return cv2.cvtColor(cv2.imread(f["path"])[CROP - f["recorded_crop"]:], cv2.COLOR_BGR2RGB)


def run_model(name, frames, picks, device):
    model = Depth(name, device)
    scans, scans_dark, scans_hue, full = [], [], [], {}
    t0 = time.perf_counter()
    for i in range(0, len(frames), 64):
        batch = [read(f) for f in frames[i:i + 64]]
        crops = [f["crop"] for f in frames[i:i + 64]]
        for tag, imgs, store in (("orig", batch, scans), ("dark", [darken(b) for b in batch], scans_dark),
                                 ("hue", [hue_shift(b) for b in batch], scans_hue)):
            d = model(imgs)
            store += [scan(di, c) for di, c in zip(d, crops)]
            if tag == "orig":
                for k, di in enumerate(d):
                    if i + k in picks:
                        full[i + k] = di
    if device == "cuda":
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    return np.array(scans), np.array(scans_dark), np.array(scans_hue), full, sec


def scale_ratios(frames, scans):
    """Pairs 0.5 s apart in straight forward flight; ratio of depth shrink to distance moved."""
    W = scans.shape[1]
    ahead = np.median(scans[:, W // 2 - 16: W // 2 + 16], axis=1)
    ratios = []
    for i in range(len(frames)):
        for j in range(i + 1, min(i + 12, len(frames))):
            a, b = frames[i], frames[j]
            if a["trial"] != b["trial"] or b["t"] - a["t"] < 0.45:
                continue
            if b["t"] - a["t"] > 0.7:
                break
            dx = b["x"] - a["x"]
            straight = a["cmd"] == [0.2, 0.0] and b["cmd"] == [0.2, 0.0] and abs(b["y"] - a["y"]) < 0.03
            if straight and dx > 0.06 and ahead[i] < 3.0 and ahead[j] < 3.0:
                ratios.append(-(ahead[j] - ahead[i]) / dx)
            break
    return np.array(ratios)


def montage(frames, depths, scans, picks, path, title):
    rows = []
    for i in picks:
        im = read(frames[i])
        rgb = cv2.resize(im, (320, 200 * im.shape[0] // 400))
        d = depths[i]
        dn = (255 * (d - d.min()) / (np.ptp(d) + 1e-6)).astype(np.uint8)
        dc = cv2.resize(cv2.applyColorMap(dn, cv2.COLORMAP_TURBO)[..., ::-1], (rgb.shape[1], rgb.shape[0]))
        s = scans[i]
        plot = np.full((rgb.shape[0], 320, 3), 255, np.uint8)
        lo, hi = np.percentile(scans, 1), np.percentile(scans, 99)
        ys = (rgb.shape[0] - 10 - (s - lo) / (hi - lo + 1e-6) * (rgb.shape[0] - 20)).clip(0, rgb.shape[0] - 1)
        xs = np.linspace(0, 319, len(s))
        cv2.polylines(plot, [np.stack([xs, ys], 1).astype(np.int32)], False, (20, 20, 160), 2)
        cv2.putText(plot, f"{frames[i]['trial']} t={frames[i]['t']:.1f}s", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
        cv2.putText(plot, f"scan {lo:.2f}..{hi:.2f} (higher=up)", (5, rgb.shape[0] - 3), cv2.FONT_HERSHEY_SIMPLEX, .35, (90, 90, 90), 1)
        rows.append(np.concatenate([rgb, dc, plot], 1))
    img = np.concatenate(rows, 0)
    head = np.full((24, img.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
    cv2.imwrite(str(path), np.concatenate([head, img], 0)[..., ::-1])


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    frames = load_frames()
    bright = np.array([cv2.imread(f["path"], cv2.IMREAD_REDUCED_GRAYSCALE_4).mean() for f in frames])
    print(f"{len(frames)} frames from {len({f['trial'] for f in frames})} trials")
    rng = np.random.default_rng(0)
    picks = [int(i) for i in list(rng.choice(len(frames), 6, replace=False)) + list(np.argsort(bright)[:3]) + list(np.argsort(bright)[-3:])]
    report = {}
    for name in MODELS:
        s, sd, sh, full, sec = run_model(name, frames, set(picks), device)
        rel = lambda a: float(np.median(np.abs(a - s) / (np.abs(s) + 1e-6)))
        r = dict(seconds_for_3x_frames=round(sec, 1), ms_per_frame_gpu=round(1000 * sec / (3 * len(frames)), 2),
                 dark_median_rel_change=rel(sd), hue_median_rel_change=rel(sh))
        if name == "metric":
            ratios = scale_ratios(frames, s)
            r.update(scale_pairs=len(ratios), scale_ratio_median=float(np.median(ratios)),
                     scale_ratio_iqr=[float(np.percentile(ratios, 25)), float(np.percentile(ratios, 75))],
                     ahead_depth_percentiles_m=[round(float(v), 2) for v in np.percentile(s[:, s.shape[1] // 2], [5, 50, 95])])
        report[name] = r
        print(name, json.dumps(r))
        montage(frames, full, s, picks, OUT / f"montage_{name}.png",
                f"{name}: RGB | depth (near/far colors differ by model) | 1-D scan; rows 1-6 random, 7-9 darkest, 10-12 brightest")
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
