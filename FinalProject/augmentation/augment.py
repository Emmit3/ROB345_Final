"""
augment.py - label-safe augmentation for drone demo trials.

Trial layout:
    trial_XX/images/frame_000000.jpg ...
    trial_XX/data_log.json   (list of {image_path, state, action, timestamp})
    trial_XX/masks/frame_000000.png   <- created by `cache_masks` (pole = 255)

Usage:
    python augment.py masks   data/trial_*          # compute + cache pole masks
    python augment.py preview data/trial_00 --n 12  # write original|augmented pairs to ./preview

Everything here keeps geometry unchanged, so action labels stay valid.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# 1. Pole masks (HSV threshold; swap in SAM 2 masks later by writing the same PNGs)
# ----------------------------------------------------------------------------
# OpenCV HSV: H 0-179, S 0-255, V 0-255. Each color is a list of (lo, hi) ranges (a list lets a
# color wrap around hue 0, like red). These are STARTING POINTS: tune them on your frames, and
# add a new entry (e.g. "orange") if you ever use another pole color.
# To tune: `python augment.py probe some_frame.jpg X Y` prints the HSV of the pixels at (X, Y).
POLE_COLORS = {
    "blue": [((95, 80, 40), (130, 255, 255))],
    "pink": [((140, 60, 100), (179, 255, 255))],
    # Red/salmon poles (trials 69-91, 2026-12-12) measure H 160-179 and 0-6, S 100-170, V 115-230
    # (pinker and darker when close or shaded); red wraps hue 0. Turf is H ~45-53, the lime wall ~35.
    "red": [((0, 70, 80), (12, 255, 255)), ((155, 70, 80), (179, 255, 255))],
}


def pole_mask_hsv(frame_bgr, color="blue", min_area=30):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in POLE_COLORS[color]:
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    return keep


def detect_pole_color(trial_dir, n=12):
    """Pick the preset whose pixels cover the most area in n evenly spaced frames of the trial."""
    files = sorted((Path(trial_dir) / "images").glob("*.jpg"))
    pick = [files[i] for i in np.linspace(0, len(files) - 1, min(n, len(files))).astype(int)]
    frames = [cv2.imread(str(p)) for p in pick]
    scores = {c: float(np.mean([(pole_mask_hsv(f, c) > 0).mean() for f in frames])) for c in POLE_COLORS}
    return max(scores, key=scores.get), scores


def cache_masks(trial_dir, color="auto"):
    """Write masks/<frame>.png (pole = 255) and masks/pole_color.txt. color: 'auto' or a POLE_COLORS key."""
    trial_dir = Path(trial_dir)
    scores = None
    if color == "auto":
        color, scores = detect_pole_color(trial_dir)
    out = trial_dir / "masks"
    out.mkdir(exist_ok=True)
    (out / "pole_color.txt").write_text(color)
    for p in sorted((trial_dir / "images").glob("*.jpg")):
        frame = cv2.imread(str(p))
        cv2.imwrite(str(out / (p.stem + ".png")), pole_mask_hsv(frame, color))
    note = "" if scores is None else "  (pixel fraction: " + ", ".join(f"{c} {v:.4f}" for c, v in scores.items()) + ")"
    print(f"{trial_dir.name}: {color}{note}")


# ----------------------------------------------------------------------------
# 2. Individual augmentations
# ----------------------------------------------------------------------------
def sample_pole_color(rng):
    """One color per sample, shared by all poles and all frames in the sample.
    hue: 0-179. sat / val are the TARGET typical saturation / brightness (0-255) of the poles,
    so the result looks the same whether the source poles were blue or pink."""
    if rng.random() < 0.25:  # neutral: black / gray / white
        return dict(hue=0.0, sat=0.0, val=float(rng.choice([40, 130, 235])))
    return dict(hue=float(rng.uniform(0, 179)), sat=float(rng.uniform(110, 230)), val=float(rng.uniform(100, 230)))


def recolor(frame_bgr, mask, hue, sat, val):
    """Recolor the masked poles to (hue, typical saturation `sat`, typical brightness `val`).
    Saturation and brightness are rescaled relative to the poles' CURRENT median, so shading and
    highlights survive and a pale pink pole can become as vivid as a blue one."""
    sel = mask > 127
    if sel.sum() < 10:
        return frame_bgr
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    med_s = max(float(np.median(hsv[..., 1][sel])), 20.0)
    med_v = max(float(np.median(hsv[..., 2][sel])), 20.0)
    hsv[..., 0] = hue
    hsv[..., 1] = np.clip(hsv[..., 1] * np.clip(sat / med_s, 0.0, 6.0), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * np.clip(val / med_v, 0.1, 6.0), 0, 255)
    recolored = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    # blend in BGR (not HSV) so feathered edges don't pass through odd hues
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
    out = frame_bgr.astype(np.float32) * (1 - soft) + recolored * soft
    return np.clip(out, 0, 255).astype(np.uint8)


def sample_lighting(rng, strength=1.0):
    return dict(
        brightness=rng.uniform(-0.15, 0.15) * strength,
        contrast=1 + rng.uniform(-0.3, 0.3) * strength,
        gamma=float(np.exp(rng.uniform(-0.4, 0.4) * strength)),
        temp=rng.uniform(-1, 1) * strength,       # -1 cool ... +1 warm
        vignette=rng.uniform(0, 0.5) * strength,
    )


_vig_cache = {}


def _vignette_map(h, w):
    if (h, w) not in _vig_cache:
        yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
        _vig_cache[(h, w)] = (((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.5).astype(np.float32)
    return _vig_cache[(h, w)]


def apply_lighting(img, p):
    """img: float32 BGR in [0, 1]."""
    img = img * np.array([1 - 0.12 * p["temp"], 1.0, 1 + 0.12 * p["temp"]], np.float32)
    img = (img - 0.5) * p["contrast"] + 0.5 + p["brightness"]
    img = np.clip(img, 0, 1) ** p["gamma"]
    if p["vignette"] > 0:
        h, w = img.shape[:2]
        img = img * (1 - p["vignette"] * _vignette_map(h, w))[..., None]
    return np.clip(img, 0, 1)


def motion_blur(img, length, angle):
    length = int(length) | 1  # force odd
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    M = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle, 1)
    k = cv2.warpAffine(k, M, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k)


def rotate(img, angle_deg, border="reflect"):
    """Rotate about the image center (mimics small camera roll). Same size out as in.
    border="reflect": fill the corners by mirroring the edge pixels (scale unchanged).
    border="zoom":    scale up just enough that no corners show (shrinks the field of view)."""
    h, w = img.shape[:2]
    a = np.deg2rad(abs(angle_deg))
    scale = np.cos(a) + max(h / w, w / h) * np.sin(a) if border == "zoom" else 1.0
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, scale)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def jpeg(img_u8, quality):
    ok, buf = cv2.imencode(".jpg", img_u8, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ----------------------------------------------------------------------------
# 3. Full pipeline: parameters sampled ONCE per sample (clip), applied to every frame
# ----------------------------------------------------------------------------
class ClipAugment:
    def __init__(self, p_recolor=0.7, p_blur=0.4, p_noise=0.5, p_jpeg=0.3,
                 light_drift=True, strength=1.0,
                 p_rotate=0.5, max_rot_deg=4.0, rot_border="reflect"):
        self.p_recolor, self.p_blur, self.p_noise, self.p_jpeg = p_recolor, p_blur, p_noise, p_jpeg
        self.light_drift, self.strength = light_drift, strength
        self.p_rotate, self.max_rot_deg, self.rot_border = p_rotate, max_rot_deg, rot_border

    def sample(self, rng):
        light_a = sample_lighting(rng, self.strength)
        return dict(
            color=sample_pole_color(rng) if rng.random() < self.p_recolor else None,
            light_a=light_a,
            light_b=sample_lighting(rng, self.strength) if self.light_drift else light_a,
            blur=(rng.integers(3, 10), rng.uniform(0, 180)) if rng.random() < self.p_blur else None,
            noise=rng.uniform(0.005, 0.03) if rng.random() < self.p_noise else None,
            jpeg=int(rng.integers(40, 95)) if rng.random() < self.p_jpeg else None,
            # camera-roll wobble: angle(t) = amp * sin(2*pi*(cycles*t + phase)), never beyond max_rot_deg
            rot=dict(amp=float(rng.uniform(0.3, 1.0) * self.max_rot_deg),
                     cycles=float(rng.uniform(1, 4)), phase=float(rng.random()))
            if rng.random() < self.p_rotate else None,
        )

    def __call__(self, frames_bgr, masks, rng=None, params=None, times=None):
        """frames_bgr / masks: lists of uint8 arrays. Returns (frames, params).
        times: optional position of each frame in the whole clip (0..1), for processing a
        long video in chunks while keeping lighting/roll drift continuous."""
        rng = rng or np.random.default_rng()
        P = params or self.sample(rng)
        n, out = len(frames_bgr), []
        for i, (f, m) in enumerate(zip(frames_bgr, masks)):
            t = times[i] if times is not None else (i / (n - 1) if n > 1 else 0.0)
            if P["color"] is not None:
                f = recolor(f, m, **P["color"])
            if P["rot"] is not None:                 # geometry goes after recoloring (needs the mask)
                r = P["rot"]
                f = rotate(f, r["amp"] * np.sin(2 * np.pi * (r["cycles"] * t + r["phase"])), self.rot_border)
            light = {k: P["light_a"][k] + (P["light_b"][k] - P["light_a"][k]) * t for k in P["light_a"]}
            x = apply_lighting(f.astype(np.float32) / 255.0, light)
            if P["blur"] is not None:
                x = motion_blur(x, *P["blur"])
            if P["noise"] is not None:               # sensor noise is independent per frame
                x = x + rng.normal(0, P["noise"], x.shape).astype(np.float32)
            f = (np.clip(x, 0, 1) * 255).astype(np.uint8)
            if P["jpeg"] is not None:
                f = jpeg(f, P["jpeg"])
            out.append(f)
        return out, P


# ----------------------------------------------------------------------------
# 4. PyTorch dataset (on-the-fly augmentation)
# ----------------------------------------------------------------------------
def fit_to_size(img, size=(370, 640), mode="crop_top", crop_h=370):
    """
    Make frames (and masks) from different trials the same shape. size = (H, W).

    mode="crop_top": trials with a smaller crop_top are taller and contain extra rows at the
        TOP. Drop those rows so every trial shows the same view (no distortion), then resize
        only if `size` differs from what is left (e.g. to downscale for speed).
    mode="resize":   plain resize to `size`. Squashes the taller frames by a few percent.
    Works on 3-channel images and 2D masks.
    """
    h, w = img.shape[:2]
    if mode == "crop_top" and h > crop_h:
        img = img[h - crop_h:]
        h = crop_h
    if (h, w) != tuple(size):
        interp = cv2.INTER_AREA if size[0] * size[1] < h * w else cv2.INTER_LINEAR
        img = cv2.resize(img, (size[1], size[0]), interpolation=interp)
    return img


def _vec(v):
    return list(v.values()) if isinstance(v, dict) else list(v)


def _load_mask(trial_dir, image_path, frame):
    trial_dir = Path(trial_dir)
    mp = trial_dir / "masks" / (Path(image_path).stem + ".png")
    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.exists() else None
    if m is None:
        raise FileNotFoundError(f"No cached pole mask at {mp}. Run: python augment.py masks {trial_dir}")
    return m


try:
    import torch
    from torch.utils.data import Dataset

    class DroneTrials(Dataset):
        """
        Split by TRIAL before building this (train_dirs vs val_dirs), never by frame.
        history=1 -> one frame; history=k -> k consecutive frames (same augmentation params).
        Returns RGB float [0,1] of shape (history, 3, H, W), plus action and state.
        Apply ImageNet mean/std normalization in your model/transform.
        """

        def __init__(self, trial_dirs, augment=True, p_clean=0.3, history=1, aug=None,
                     size=(370, 640), resize_mode="crop_top", crop_h=370, stride=1):
            self.trials, self.index = [], []
            for ti, d in enumerate(map(Path, trial_dirs)):
                log = json.load(open(d / "data_log.json"))
                self.trials.append((d, log))
                self.index += [(ti, fi) for fi in range(len(log))]
            self.augment, self.p_clean, self.history, self.stride = augment, p_clean, history, stride
            self.aug = aug or ClipAugment()
            self.fit_kw = dict(size=tuple(size), mode=resize_mode, crop_h=crop_h)

        def __len__(self):
            return len(self.index)

        def __getitem__(self, i):
            ti, fi = self.index[i]
            d, log = self.trials[ti]
            idxs = [max(fi - k * self.stride, 0) for k in range(self.history - 1, -1, -1)]
            raw = [cv2.imread(str(d / "images" / Path(log[j]["image_path"]).name)) for j in idxs]
            frames = [fit_to_size(f, **self.fit_kw) for f in raw]
            rng = np.random.default_rng()   # fresh entropy per call; safe across workers
            if self.augment and rng.random() >= self.p_clean:
                masks = [fit_to_size(_load_mask(d, log[j]["image_path"], f), **self.fit_kw)
                         for j, f in zip(idxs, raw)]   # masks were cached at the raw size
                # Position of each frame within the WHOLE trial (0..1), so lighting and roll
                # drift slowly across the trial instead of cycling inside a short history window.
                times = [j / max(len(log) - 1, 1) for j in idxs]
                frames, _ = self.aug(frames, masks, rng, times=times)
            x = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames])  # (T,H,W,3)
            x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
            return dict(
                image=x,
                action=torch.tensor(_vec(log[fi]["action"]), dtype=torch.float32),
                state=torch.tensor(_vec(log[fi]["state"]), dtype=torch.float32),
            )
except ImportError:  # lets masks/preview work without torch installed
    pass


# ----------------------------------------------------------------------------
# 5. CLI
# ----------------------------------------------------------------------------
def _preview(trial_dir, n, out_dir="preview"):
    d = Path(trial_dir)
    frames = sorted((d / "images").glob("*.jpg"))
    aug, rng = ClipAugment(), np.random.default_rng(0)
    Path(out_dir).mkdir(exist_ok=True)
    for k, p in enumerate(random.sample(frames, min(n, len(frames)))):
        raw = cv2.imread(str(p))
        f, m = fit_to_size(raw), fit_to_size(_load_mask(d, p.name, raw))
        (g,), _ = aug([f], [m], rng)
        cv2.imwrite(f"{out_dir}/{d.name}_{k:02d}.jpg", np.hstack([f, g]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["masks", "preview", "probe"])
    ap.add_argument("trials", nargs="+")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--color", default="auto", choices=["auto", *POLE_COLORS],
                    help="pole color for `masks`; auto = pick per trial")
    a = ap.parse_args()
    if a.cmd == "probe":          # python augment.py probe frame.jpg X Y
        img, x, y = cv2.imread(a.trials[0]), int(a.trials[1]), int(a.trials[2])
        patch = cv2.cvtColor(img[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4], cv2.COLOR_BGR2HSV).reshape(-1, 3)
        print("HSV median", np.median(patch, 0).astype(int), "min", patch.min(0), "max", patch.max(0))
    else:
        for t in a.trials:
            cache_masks(t, a.color) if a.cmd == "masks" else _preview(t, a.n)