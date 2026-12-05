"""Train and validate the camera-conditioned flow policy on whole demonstrations."""

import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from dataloader import ACTION_KEYS, DEFAULT_DATA_DIR, IMAGE_SIZE, create_dataloaders, split_trials
from dinov2_encoder import IMAGE_SIZE as DINO_IMAGE_SIZE, MODEL_REVISION
from flow_matching import flow_loss
from model import FlowActionModel
from policy import FlowMatchingPolicy, action_errors, default_device, replay_actions


def training_action_limits(dataset):
    # Use only the training demonstrations, including the mirrored lateral commands.
    actions = np.array([entry["action"][:2] for trial in dataset.trials
                        for entry in trial["data_log"][trial["start"]:trial["end"]]])
    if not np.isfinite(actions).all() or not np.any(actions):
        raise ValueError("Training needs finite, nonzero planar commands")
    lateral = float(np.abs(actions[:, 1]).max())
    low = [min(0.0, float(actions[:, 0].min())), -lateral]
    high = [max(0.0, float(actions[:, 0].max())), lateral]
    return dict(action_low=low, action_high=high, action_scale=float(np.abs(actions).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, help="New run directory (default: runs/<timestamp>)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--encoder", choices=("cnn", "dinov2"), default="cnn",
                        help="Camera encoder (dinov2 uses a frozen pretrained ViT-S/14)")
    parser.add_argument("--horizon", type=int, default=1, help="Number of commands predicted per image")
    parser.add_argument("--steps", type=int, default=8, help="Euler steps per sampled plan")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-trials", type=int, nargs="+", help="Explicit training trial IDs")
    parser.add_argument("--val-trials", type=int, nargs="+", help="Explicit validation trial IDs")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.horizon, args.steps) < 1 or args.workers < 0:
        parser.error("epochs, batch size, horizon and steps must be positive, workers nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    if (args.train_trials is None) != (args.val_trials is None):
        parser.error("supply --train-trials and --val-trials together")
    train_ids, val_ids = args.train_trials, args.val_trials
    if train_ids is None:
        train_ids, val_ids = split_trials(args.data, seed=args.seed)
    if not train_ids or not val_ids or set(train_ids) & set(val_ids):
        parser.error("training and validation each need a distinct, nonempty set of trials")
    for trial in set(train_ids + val_ids):
        if not (args.data / f"trial_{trial:02d}" / "data_log.json").is_file():
            parser.error(f"missing data_log.json for trial {trial} in {args.data}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    image_size = DINO_IMAGE_SIZE if args.encoder == "dinov2" else IMAGE_SIZE
    train, val = create_dataloaders(args.data, train_trials=train_ids, val_trials=val_ids, image_size=image_size,
                                    batch_size=args.batch_size, num_workers=args.workers,
                                    normalize_actions=False, action_horizon=args.horizon)
    model_config = dict(horizon=args.horizon, feature_dim=64, encoder_type=args.encoder)
    if args.encoder == "dinov2":
        model_config["backbone_revision"] = MODEL_REVISION
    model = FlowActionModel(**model_config).to(args.device)
    optimizer = torch.optim.AdamW(model.learned_layers().parameters(), lr=args.lr)
    policy_config = dict(**training_action_limits(train.dataset), sampling_steps=args.steps)
    stats = train.dataset.get_stats()
    policy = FlowMatchingPolicy(model, stats, **policy_config)

    run = args.out or Path(__file__).resolve().parent / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True, exist_ok=False)
    print(f"Run: {run} | encoder: {args.encoder} | device: {args.device}", flush=True)
    best_mae = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in train:
            images = batch["observation"].to(args.device)
            expert = batch["action_sequence"][:, :, :2].to(args.device) / policy.action_scale
            optimizer.zero_grad(set_to_none=True)
            loss = flow_loss(model, images, expert)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(images)

        model.eval()
        predicted, reference = replay_actions(policy, val, seed=args.seed)
        metrics = action_errors(predicted, reference)
        metrics.update(epoch=epoch, train_loss=loss_sum / len(train.dataset))
        print(json.dumps(metrics), flush=True)
        with (run / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(metrics) + "\n")
        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            checkpoint = dict(model=model.learned_layers().state_dict(), model_config=model_config,
                              policy_config=policy_config, stats=stats, action_keys=ACTION_KEYS,
                              train_trials=[t["trial_number"] for t in train.dataset.trials],
                              val_trials=[t["trial_number"] for t in val.dataset.trials],
                              seed=args.seed, epoch=epoch, metrics=metrics)
            temporary = run / "best.pt.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(run / "best.pt")
    print(f"Best checkpoint: {run / 'best.pt'} (validation MAE {best_mae:.4f} m/s)")


if __name__ == "__main__":
    main()
