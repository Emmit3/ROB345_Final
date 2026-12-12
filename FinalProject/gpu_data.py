"""Training data on the GPU: decode each frame once, keep the dataset in GPU memory, augment there.

The CPU pipeline (dataloader.py) decodes a JPEG, resizes it and augments it in Python for every
sample of every epoch, so a fast GPU waits on the CPU. Here:

1. Every frame is decoded, cropped and resized ONCE with the same PIL resize preprocess_frame uses
   in flight, and cached under cache/gpu/ as uint8 arrays (pole masks too).
2. The frames of the requested trials are loaded into GPU memory (about 0.1 MB per frame at the
   DINOv2 size, so the 68 clean trials take about 2.5 GB with masks).
3. Batches are gathered on the GPU and augmented there with batched tensor operations that follow
   dataloader.py: label-consistent mirroring, plus either affine + colour jitter (mask_augment=0)
   or, for a mask_augment fraction, the augmentation/augment.py camera chain (pole recolouring,
   camera roll, lighting, motion blur, sensor noise, JPEG). With mask_augment > 0 the remaining
   samples keep their recorded appearance, as in the CPU pipeline.

Labels, trimming, action windows and normalisation statistics still come from CrazyflieILDataset,
so both pipelines train on exactly the same samples.
"""

import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torchvision.io import decode_jpeg, encode_jpeg

from augmentation.augment import _load_mask
from dataloader import IMAGENET_MEAN, IMAGENET_STD, MIRROR_ACTION

CACHE_VERSION = 1
DEFAULT_CACHE = Path(__file__).resolve().parent / "cache" / "gpu"


# ----------------------------------------------------------------------------- frame cache

def _cache_path(cache_dir, trial, size):
    h, w = size
    folder = trial["trial_dir"].resolve()
    source = hashlib.sha1(str(folder.parent).encode()).hexdigest()[:8]     # keeps datasets apart
    crop = trial["metadata"]["crop_top"] + trial["extra_crop"]
    return Path(cache_dir) / f"{source}_{folder.name}_crop{crop}_{h}x{w}_v{CACHE_VERSION}.npz"


def _decode(trial, entry, size, with_mask):
    bgr = cv2.imread(str(trial["trial_dir"] / entry["image_path"]))
    if bgr is None:
        raise ValueError(f"Failed to load image: {trial['trial_dir'] / entry['image_path']}")
    crop = trial["extra_crop"]
    rgb = cv2.cvtColor(bgr[crop:], cv2.COLOR_BGR2RGB)
    image = np.asarray(T.Resize(size)(Image.fromarray(rgb)))      # identical to preprocess_frame
    mask = None
    if with_mask:
        m = _load_mask(trial["trial_dir"], entry["image_path"], bgr)
        mask = cv2.resize(m[crop:], (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
    return image, mask


def cached_trial(trial, size, cache_dir=DEFAULT_CACHE, with_mask=True, threads=16):
    """uint8 images [n, H, W, 3] and masks [n, H, W] for every frame of the trial's log."""
    path = _cache_path(cache_dir, trial, size)
    log = trial["data_log"]
    if path.exists():
        data = np.load(path)
        if len(data["images"]) == len(log) and (not with_mask or "masks" in data):
            return data["images"], (data["masks"] if with_mask else None)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_masks = (trial["trial_dir"] / "masks").is_dir()
    with ThreadPoolExecutor(threads) as pool:     # OpenCV and PIL release the GIL while decoding
        decoded = list(pool.map(lambda e: _decode(trial, e, size, has_masks), log))
    images = np.stack([d[0] for d in decoded])
    arrays = dict(images=images)
    if has_masks:
        arrays["masks"] = np.stack([d[1] for d in decoded])
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)
    if with_mask and not has_masks:
        raise FileNotFoundError(f"{trial['trial_dir']} has no masks/ folder for mask augmentation")
    return images, arrays.get("masks") if with_mask else None


class GPUFrames:
    """A CrazyflieILDataset's samples, with every frame resident in GPU memory."""

    def __init__(self, dataset, device, with_mask=False, cache_dir=DEFAULT_CACHE, verbose=True):
        self.dataset = dataset
        self.device = torch.device(device)
        size = tuple(dataset.image_size)
        horizon = dataset.action_horizon or 1
        # Fill preallocated tensors trial by trial: concatenating per-trial copies would briefly need
        # twice the dataset in GPU memory, which on a laptop spills into (scarce) system RAM.
        total = sum(len(trial["data_log"]) for trial in dataset.trials)
        self.images = torch.empty((total, 3, *size), dtype=torch.uint8, device=self.device)   # [frames, 3, H, W]
        self.masks = torch.empty((total, *size), dtype=torch.uint8, device=self.device) if with_mask else None
        base, offsets = 0, []
        for trial in dataset.trials:
            imgs, msk = cached_trial(trial, size, cache_dir, with_mask)
            n = len(imgs)
            self.images[base:base + n] = torch.from_numpy(imgs).to(self.device).permute(0, 3, 1, 2)
            if with_mask:
                self.masks[base:base + n] = torch.from_numpy(msk).to(self.device)
            del imgs, msk
            offsets.append(base)
            base += n
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        frame_index, actions = [], []
        for t, i in dataset.samples:
            log = dataset.trials[t]["data_log"]
            frame_index.append(offsets[t] + i)
            actions.append([step["action"] for step in log[i:i + horizon]])
        self.frame_index = torch.tensor(frame_index, device=self.device)
        self.actions = torch.tensor(np.array(actions, np.float32), device=self.device)   # [samples, horizon, 4]
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        if verbose:
            gb = (self.images.numel() + (self.masks.numel() if with_mask else 0)) / 1e9
            print(f"GPU data: {len(self)} samples, {len(self.images)} frames, {gb:.2f} GB on {self.device}", flush=True)

    def __len__(self):
        return len(self.frame_index)

    def normalize(self, images01):
        return (images01 - self.mean) / self.std

    def batches(self, batch_size, shuffle=False, generator=None, augment=None, cpu_labels=False,
                weights=None, drop_last=False):
        """weights: per-sample draw weights (CPU tensor); an epoch then draws len(self) samples with
        replacement in proportion to them. drop_last skips a final batch smaller than batch_size."""
        if weights is not None:
            order = torch.multinomial(weights, len(self), replacement=True, generator=generator)
        else:
            order = (torch.randperm(len(self), generator=generator) if shuffle else torch.arange(len(self)))
        for start in range(0, len(self), batch_size):
            if drop_last and start + batch_size > len(self):
                break
            idx = order[start:start + batch_size].to(self.device)
            frames = self.frame_index[idx]
            images = self.images[frames]
            actions = self.actions[idx]
            if augment is not None:
                masks = self.masks[frames] if self.masks is not None else None
                images, actions = augment(images, masks, actions)
            else:
                images = images.float() / 255
            batch = dict(observation=self.normalize(images), action_sequence=actions, action=actions[:, 0])
            if cpu_labels:
                batch["action"] = batch["action"].cpu()
            yield batch


class BatchSource:
    """Re-iterable view, so policy.replay_actions can loop over GPU batches like a DataLoader."""

    def __init__(self, frames, batch_size, **kwargs):
        self.frames, self.batch_size, self.kwargs = frames, batch_size, kwargs

    def __iter__(self):
        return self.frames.batches(self.batch_size, **self.kwargs)

    def __len__(self):
        return math.ceil(len(self.frames) / self.batch_size)


# ----------------------------------------------------------------------------- colour helpers

def rgb_to_hsv(x):
    """[B, 3, H, W] RGB in [0, 1] -> H, S, V in [0, 1]."""
    r, g, b = x.unbind(1)
    maxc, _ = x.max(1)
    minc, _ = x.min(1)
    delta = maxc - minc
    s = torch.where(maxc > 0, delta / maxc.clamp_min(1e-8), torch.zeros_like(maxc))
    safe = delta.clamp_min(1e-8)
    h = torch.where(maxc == r, ((g - b) / safe) % 6,
                    torch.where(maxc == g, (b - r) / safe + 2, (r - g) / safe + 4)) / 6
    h = torch.where(delta > 0, h, torch.zeros_like(h))
    return h % 1.0, s, maxc


def hsv_to_rgb(h, s, v):
    i = torch.floor(h * 6)
    f = h * 6 - i
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    i = i.long() % 6
    choices = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = torch.zeros(h.shape + (3,), device=h.device, dtype=h.dtype)
    for k, (r, g, b) in enumerate(choices):
        sel = i == k
        out[sel] = torch.stack((r[sel], g[sel], b[sel]), -1)
    return out.permute(0, 3, 1, 2)


def gaussian_blur5(x):
    """OpenCV GaussianBlur((5, 5), 0): sigma 1.1, reflect-101 border."""
    k1 = torch.exp(-((torch.arange(5, device=x.device) - 2.0) ** 2) / (2 * 1.1 ** 2))
    k1 = k1 / k1.sum()
    c = x.shape[1]
    x = F.pad(x, (2, 2, 2, 2), mode="reflect")
    x = F.conv2d(x, k1.view(1, 1, 1, 5).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k1.view(1, 1, 5, 1).repeat(c, 1, 1, 1), groups=c)


def affine_grid_sample(x, matrices, mode="bilinear", padding="zeros"):
    """Apply per-sample 2x3 pixel-space inverse maps (output pixel -> input pixel, about the centre)."""
    b, _, h, w = x.shape
    # Convert pixel-space maps to the normalized coordinates affine_grid expects.
    sx, sy = w / 2, h / 2
    theta = torch.empty(b, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = matrices[:, 0, 0]
    theta[:, 0, 1] = matrices[:, 0, 1] * sy / sx
    theta[:, 1, 0] = matrices[:, 1, 0] * sx / sy
    theta[:, 1, 1] = matrices[:, 1, 1]
    theta[:, 0, 2] = matrices[:, 0, 2] / sx
    theta[:, 1, 2] = matrices[:, 1, 2] / sy
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode=mode, padding_mode=padding, align_corners=False)


# ----------------------------------------------------------------------------- augmentation

class GPUAugment:
    """Batched GPU version of the training augmentation in dataloader.py and augmentation/augment.py."""

    def __init__(self, mask_augment=0.0, device="cuda", seed=0,
                 p_recolor=0.7, p_blur=0.4, p_noise=0.5, p_jpeg=0.3, p_rotate=0.5, max_rot_deg=4.0):
        self.mask_augment = mask_augment
        self.device = torch.device(device)
        self.g = torch.Generator(device=self.device)
        self.g.manual_seed(seed)
        self.p = dict(recolor=p_recolor, blur=p_blur, noise=p_noise, jpeg=p_jpeg, rotate=p_rotate)
        self.max_rot_deg = max_rot_deg
        self.mirror = torch.tensor(MIRROR_ACTION, device=self.device)

    def reseed(self, seed):
        self.g.manual_seed(seed)

    def rand(self, *shape):
        return torch.rand(*shape, generator=self.g, device=self.device)

    def uniform(self, n, lo, hi):
        return lo + (hi - lo) * self.rand(n)

    def __call__(self, images_u8, masks_u8, actions):
        x = images_u8.float() / 255
        n = len(x)
        if self.mask_augment > 0:
            chosen = self.rand(n) < self.mask_augment
            if chosen.any():
                x[chosen] = self.camera_chain(x[chosen], masks_u8[chosen])
        else:
            x = self.affine_and_jitter(x)
        flip = self.rand(n) < .5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        actions = torch.where(flip.view(-1, 1, 1), actions * self.mirror, actions)
        return x, actions

    # -- mask_augment = 0: torchvision RandomAffine(3, (.05, .08), (.95, 1.08)) + ColorJitter(.3, .3, .3, .05)
    def affine_and_jitter(self, x):
        n, _, h, w = x.shape
        angle = torch.deg2rad(self.uniform(n, -3, 3))
        scale = self.uniform(n, .95, 1.08)
        tx = torch.round(self.uniform(n, -.05 * w, .05 * w))
        ty = torch.round(self.uniform(n, -.08 * h, .08 * h))
        # forward: out = s R in + t (about the centre); inverse: in = R^-1 (out - t) / s
        c, s = torch.cos(angle), torch.sin(angle)
        inv = torch.zeros(n, 2, 3, device=x.device)
        inv[:, 0, 0], inv[:, 0, 1] = c / scale, s / scale
        inv[:, 1, 0], inv[:, 1, 1] = -s / scale, c / scale
        inv[:, 0, 2] = -(inv[:, 0, 0] * tx + inv[:, 0, 1] * ty)
        inv[:, 1, 2] = -(inv[:, 1, 0] * tx + inv[:, 1, 1] * ty)
        x = affine_grid_sample(x, inv, mode="nearest")             # RandomAffine defaults: nearest, fill 0
        for op in torch.randperm(4, generator=torch.Generator().manual_seed(int(self.rand(1).item() * 2**31))):
            if op == 0:   # brightness
                x = (x * self.uniform(n, .7, 1.3).view(-1, 1, 1, 1)).clamp(0, 1)
            elif op == 1:  # contrast: blend with the mean grey level
                gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).mean((1, 2)).view(-1, 1, 1, 1)
                f = self.uniform(n, .7, 1.3).view(-1, 1, 1, 1)
                x = (f * x + (1 - f) * gray).clamp(0, 1)
            elif op == 2:  # saturation: blend with greyscale
                gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
                f = self.uniform(n, .7, 1.3).view(-1, 1, 1, 1)
                x = (f * x + (1 - f) * gray).clamp(0, 1)
            else:          # hue shift by up to 0.05 of the colour wheel
                hh, ss, vv = rgb_to_hsv(x)
                x = hsv_to_rgb((hh + self.uniform(n, -.05, .05).view(-1, 1, 1)) % 1.0, ss, vv)
        return x

    # -- mask_augment > 0: augmentation/augment.py ClipAugment(light_drift=False) on single frames
    def camera_chain(self, x, masks):
        n, _, h, w = x.shape
        dev = x.device
        # 1. Pole recolouring (OpenCV HSV units: H 0-180, S and V 0-255).
        recolor = self.rand(n) < self.p["recolor"]
        mask_ok = (masks > 127).flatten(1).sum(1) >= 10
        recolor &= mask_ok
        if recolor.any():
            idx = recolor.nonzero().squeeze(1)
            xs, ms = x[idx], masks[idx] > 127
            k = len(idx)
            neutral = self.rand(k) < .25
            val_choices = torch.tensor([40., 130., 235.], device=dev)
            hue = torch.where(neutral, torch.zeros(k, device=dev), self.uniform(k, 0, 179))
            sat = torch.where(neutral, torch.zeros(k, device=dev), self.uniform(k, 110, 230))
            val = torch.where(neutral, val_choices[(self.rand(k) * 3).long().clamp(max=2)], self.uniform(k, 100, 230))
            hh, ss, vv = rgb_to_hsv(xs)
            s255, v255 = ss * 255, vv * 255
            nan = torch.tensor(float("nan"), device=dev)
            med_s = torch.where(ms, s255, nan).flatten(1).nanmedian(1).values.clamp_min(20)
            med_v = torch.where(ms, v255, nan).flatten(1).nanmedian(1).values.clamp_min(20)
            s_new = (s255 * (sat / med_s).clamp(0, 6).view(-1, 1, 1)).clamp(0, 255).floor()
            v_new = (v255 * (val / med_v).clamp(.1, 6).view(-1, 1, 1)).clamp(0, 255).floor()
            h_new = (hue.floor() / 180).view(-1, 1, 1).expand_as(hh)
            recolored = hsv_to_rgb(h_new, s_new / 255, v_new / 255)
            soft = gaussian_blur5(ms.float().unsqueeze(1))
            x[idx] = (xs * (1 - soft) + recolored * soft).clamp(0, 1)
        # 2. Camera roll about the centre, mirrored borders.
        rotate = self.rand(n) < self.p["rotate"]
        if rotate.any():
            idx = rotate.nonzero().squeeze(1)
            k = len(idx)
            amp = self.uniform(k, .3, 1.0) * self.max_rot_deg
            angle = torch.deg2rad(amp * torch.sin(2 * math.pi * self.rand(k)))
            c, s = torch.cos(angle), torch.sin(angle)
            inv = torch.zeros(k, 2, 3, device=dev)
            inv[:, 0, 0], inv[:, 0, 1], inv[:, 1, 0], inv[:, 1, 1] = c, -s, s, c
            x[idx] = affine_grid_sample(x[idx], inv, mode="bilinear", padding="reflection")
        # 3. Lighting: white balance, contrast, brightness, gamma, vignette (always applied).
        temp = self.uniform(n, -1, 1).view(-1, 1, 1)
        gains = torch.stack((1 + .12 * temp, torch.ones_like(temp), 1 - .12 * temp), 1)   # RGB order
        x = x * gains
        x = (x - .5) * self.uniform(n, .7, 1.3).view(-1, 1, 1, 1) + .5 + self.uniform(n, -.15, .15).view(-1, 1, 1, 1)
        x = x.clamp(0, 1) ** torch.exp(self.uniform(n, -.4, .4)).view(-1, 1, 1, 1)
        yy, xx = torch.meshgrid(torch.linspace(0, 1, h, device=dev), torch.linspace(0, 1, w, device=dev), indexing="ij")
        vignette_map = ((xx - .5) ** 2 + (yy - .5) ** 2) / .5
        x = (x * (1 - self.uniform(n, 0, .5).view(-1, 1, 1, 1) * vignette_map)).clamp(0, 1)
        # 4. Motion blur: a line kernel of 3-9 px at a random angle.
        blur = self.rand(n) < self.p["blur"]
        if blur.any():
            idx = blur.nonzero().squeeze(1)
            k = len(idx)
            length = (torch.floor(self.uniform(k, 3, 10)).long() | 1).float()
            angle = torch.deg2rad(self.uniform(k, 0, 180))
            r = torch.arange(-4, 5, device=dev, dtype=torch.float32)
            dy, dx = torch.meshgrid(r, r, indexing="ij")
            ca, sa = torch.cos(angle).view(-1, 1, 1), torch.sin(angle).view(-1, 1, 1)
            along = dx * ca - dy * sa
            across = dx * sa + dy * ca
            kernel = (1 - across.abs()).clamp_min(0) * (along.abs() <= (length.view(-1, 1, 1) - 1) / 2 + .5)
            kernel = kernel / kernel.sum((1, 2), keepdim=True).clamp_min(1e-6)
            xb = F.pad(x[idx], (4, 4, 4, 4), mode="reflect").reshape(1, 3 * k, h + 8, w + 8)
            weight = kernel.repeat_interleave(3, 0).unsqueeze(1)
            x[idx] = F.conv2d(xb, weight, groups=3 * k).reshape(k, 3, h, w)
        # 5. Sensor noise, independent per pixel.
        noise = self.rand(n) < self.p["noise"]
        if noise.any():
            sigma = torch.where(noise, self.uniform(n, .005, .03), torch.zeros(n, device=dev)).view(-1, 1, 1, 1)
            x = x + sigma * torch.randn(x.shape, generator=self.g, device=dev)
        x = (x.clamp(0, 1) * 255).floor() / 255          # back to 8-bit like the CPU chain
        # 6. JPEG re-compression at quality 40-94 (encoded on the GPU, decoded by nvJPEG).
        jpeg = (self.rand(n) < self.p["jpeg"]).nonzero().squeeze(1).tolist()
        if jpeg:
            qualities = torch.floor(self.uniform(len(jpeg), 40, 95)).long().tolist()
            u8 = (x[jpeg] * 255).round().to(torch.uint8)
            encoded = [encode_jpeg(img, quality=q) for img, q in zip(u8, qualities)]
            decoded = decode_jpeg([e.cpu() for e in encoded], device=dev)
            x[jpeg] = torch.stack(decoded).float() / 255
        return x
