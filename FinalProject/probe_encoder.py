"""Does the frozen DINOv2 encoder see where the poles are? Linear probes on real flights only.

    python probe_encoder.py                       # train trials fit the probes, val + test trials score them
    python probe_encoder.py --stride 1            # every frame (more memory)

For each frame, the SAM pole mask gives the side of the largest visible pole (left / centre / right),
and the pilot's command gives the steering class (left / straight / right). A linear classifier is
fitted on DINOv2 patch features pooled to several grids:

- high pole-side accuracy on a grid means the features keep the pole's position at that pooling;
- pilot-steering accuracy is what any head on those features could reach with a linear readout.

Scores are balanced accuracy (mean per-class recall; chance = 1/3) on held-out flights.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dataloader import DEFAULT_DATA_DIR, create_dataloaders
from dinov2_encoder import IMAGE_SIZE, MODEL_REVISION, DinoV2Encoder
from gpu_data import GPUFrames

GRIDS = {"2x4": (2, 4), "4x8": (4, 8), "1x18 columns": (1, 18), "10x18 full": (10, 18)}
SIDES = ("left", "centre", "right")


def pole_side(mask, min_fraction=0.01):
    """Largest pole component in a mask [H, W] -> (class 0/1/2 or -1 if none, centroid x in [0, 1])."""
    binary = (mask > 0).astype(np.uint8)
    if binary.mean() < min_fraction:
        return -1, np.nan
    n, _, stats, centroids = cv2.connectedComponentsWithStats(binary)
    if n < 2:
        return -1, np.nan
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x = centroids[largest, 0] / mask.shape[1]
    # Image left is the drone's left. Thirds of the image width, with a slightly wider centre band.
    return (0 if x < .4 else 2 if x > .6 else 1), float(x)


def steering_class(vy, threshold=1e-3):
    return 0 if vy > threshold else 2 if vy < -threshold else 1     # +vy is left in the Crazyflie frame


@torch.no_grad()
def encode(frames, encoder, stride, batch_size=64):
    """Pooled features per grid (CPU float16), pole labels and steering labels for every stride-th sample."""
    picked = torch.arange(0, len(frames), stride)
    pooled = {name: [] for name in GRIDS}
    sides, xs, steer = [], [], []
    patch = encoder.backbone.config.patch_size
    for start in range(0, len(picked), batch_size):
        idx = picked[start:start + batch_size].to(frames.device)
        rows = frames.frame_index[idx]
        images = frames.normalize(frames.images[rows].float() / 255)
        with torch.autocast("cuda", torch.bfloat16):
            tokens = encoder.backbone(pixel_values=images).last_hidden_state[:, 1:, :]
        h, w = images.shape[-2] // patch, images.shape[-1] // patch
        grid = tokens.float().transpose(1, 2).reshape(len(images), -1, h, w)
        for name, size in GRIDS.items():
            pooled[name].append(F.adaptive_avg_pool2d(grid, size).flatten(1).half().cpu())
        for mask in frames.masks[rows].cpu().numpy():
            side, x = pole_side(mask)
            sides.append(side)
            xs.append(x)
        steer += [steering_class(v) for v in frames.actions[idx, 0, 1].tolist()]
    return ({k: torch.cat(v) for k, v in pooled.items()}, np.array(sides), np.array(xs), np.array(steer))


def fit_probe(x_train, y_train, x_eval, y_eval, device, epochs=300, weight_decay=1e-3, seed=0):
    """Class-balanced multinomial logistic regression; returns balanced accuracy and predictions."""
    torch.manual_seed(seed)
    keep_t, keep_e = y_train >= 0, y_eval >= 0
    # Features stay float16 on the GPU and are standardized one batch at a time: the full 10x18 grid
    # is 69k numbers per frame.
    xt = x_train[torch.from_numpy(keep_t)].to(device)
    xe = x_eval[torch.from_numpy(keep_e)].to(device)
    yt = torch.from_numpy(y_train[keep_t]).to(device)
    ye = y_eval[keep_e]
    mean = sum(b.float().sum(0) for b in xt.split(1024)) / len(xt)
    var = sum(((b.float() - mean) ** 2).sum(0) for b in xt.split(1024)) / len(xt)
    std = var.sqrt() + 1e-4

    def scaled(x):
        return (x.float() - mean) / std

    counts = torch.bincount(yt, minlength=3).float()
    weights = counts.sum() / (3 * counts.clamp(min=1))
    layer = torch.nn.Linear(xt.shape[1], 3).to(device)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-3, weight_decay=weight_decay)
    for _ in range(epochs):
        for batch in torch.randperm(len(xt), device=device).split(1024):
            loss = F.cross_entropy(layer(scaled(xt[batch])), yt[batch], weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        predicted = torch.cat([layer(scaled(b)).argmax(1) for b in xe.split(1024)]).cpu().numpy()
    recall = [float((predicted[ye == c] == c).mean()) if (ye == c).any() else float("nan") for c in range(3)]
    return float(np.nanmean(recall)), recall, predicted, keep_e


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split", type=Path, default=Path(__file__).resolve().parent / "il_dataset/split_clean68.json")
    parser.add_argument("--stride", type=int, default=2, help="Use every n-th training sample")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "runs/probe_encoder.json")
    args = parser.parse_args(argv)
    device = "cuda"
    split = json.loads(args.split.read_text())
    held_out = split["val_trials"] + split.get("test_trials", [])
    train, evaluation = create_dataloaders(args.data, train_trials=split["train_trials"], val_trials=held_out,
                                           image_size=IMAGE_SIZE, num_workers=0, normalize_actions=False,
                                           action_horizon=1, persistent_workers=False)
    encoder = DinoV2Encoder(64, MODEL_REVISION).to(device).eval()
    results = {}
    for name, loader, stride in (("train", train, args.stride), ("eval", evaluation, 1)):
        frames = GPUFrames(loader.dataset, device, with_mask=True)
        results[name] = encode(frames, encoder, stride)
        del frames
        torch.cuda.empty_cache()
    (f_train, side_train, _, steer_train), (f_eval, side_eval, x_eval, steer_eval) = results["train"], results["eval"]

    def share(y):
        return {label: round(float((y == c).mean()), 3) for c, label in enumerate(SIDES)} | {"none": round(float((y < 0).mean()), 3)}

    report = dict(train_frames=len(side_train), eval_frames=len(side_eval), eval_trials=held_out,
                  pole_side_share_eval=share(side_eval), steering_share_eval=share(steer_eval), probes={})
    print(f"held-out frames {len(side_eval)} | pole side {report['pole_side_share_eval']} | "
          f"pilot steering {report['steering_share_eval']}", flush=True)
    # Does the pilot steer away from the pole? Steering class against pole side on held-out frames.
    table = np.zeros((4, 3), int)
    for side, steer in zip(side_eval, steer_eval):
        table[side + 1 if side >= 0 else 0, steer] += 1
    report["pilot_steering_by_pole_side"] = {row: dict(zip(("left", "straight", "right"), map(int, table[i])))
                                             for i, row in enumerate(("none",) + SIDES)}
    print("pilot steering (left/straight/right) by pole side:", report["pilot_steering_by_pole_side"])
    for name in GRIDS:
        row = {}
        for target, yt, ye in (("pole_side", side_train, side_eval), ("pilot_steering", steer_train, steer_eval)):
            accuracy, recall, predicted, kept = fit_probe(f_train[name], yt, f_eval[name], ye, device, args.epochs)
            row[target] = dict(balanced_accuracy=round(accuracy, 3), recall=dict(zip(SIDES, (round(r, 3) for r in recall))))
            if target == "pilot_steering":
                truth = ye[kept]
                turning = truth != 1
                row[target]["turn_direction_agree"] = round(float((predicted[turning] == truth[turning]).mean()), 3)
                row[target]["false_turn"] = round(float((predicted[~turning] != 1).mean()), 3)
        report["probes"][name] = row
        print(f"{name:>13}: pole side {row['pole_side']['balanced_accuracy']:.3f} | pilot steering "
              f"{row['pilot_steering']['balanced_accuracy']:.3f} (turn agree "
              f"{row['pilot_steering']['turn_direction_agree']:.3f}, false turn {row['pilot_steering']['false_turn']:.3f})",
              flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
