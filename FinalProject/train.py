"""Train and validate the camera-conditioned flow policy on whole demonstrations."""

import argparse
import json
import math
import random
import signal
import time
from copy import deepcopy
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


def save_checkpoint(path, value):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def ignore_worker_interrupt(worker_id):
    # The parent handles terminal interrupts after an epoch. Keep active data workers alive.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--out", type=Path, help="New run directory (default: runs/<timestamp>)")
    location.add_argument("--resume", type=Path, help="Continue from the latest complete epoch in this run directory")
    location.add_argument("--pause", type=Path, metavar="RUN",
                          help="Ask the trainer in RUN to checkpoint and exit at the next epoch boundary")
    parser.add_argument("--pause-after", type=int, metavar="EPOCH", help="Checkpoint and exit after this epoch")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--encoder", choices=("cnn", "dinov2"), default="cnn",
                        help="Camera encoder (dinov2 uses a frozen pretrained ViT-S/14)")
    parser.add_argument("--horizon", type=int, default=1, help="Number of commands predicted per image")
    parser.add_argument("--pool-grid", type=int, nargs=2, default=[2, 4], metavar=("ROWS", "COLS"),
                        help="Regions the image features are averaged into before the flow head (default 2 4)")
    parser.add_argument("--steps", type=int, default=8, help="Euler steps per sampled plan")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mask-augment", type=float, default=0.0, metavar="PROBABILITY",
                        help="Use cached pole masks to augment this fraction of training observations")
    parser.add_argument("--train-trials", type=int, nargs="+", help="Explicit training trial IDs")
    parser.add_argument("--val-trials", type=int, nargs="+", help="Explicit validation trial IDs")
    parser.add_argument("--split", type=Path, help="JSON with train_trials, val_trials and optional test_trials")
    parser.add_argument("--device", help="PyTorch device (default: auto-detect)")
    parser.add_argument("--data-pipeline", choices=("gpu", "cpu"),
                        help="gpu: frames cached in GPU memory and augmented there (default on CUDA); "
                             "cpu: decode and augment in DataLoader workers")
    parser.add_argument("--progress-seconds", type=float, default=15.0,
                        help="Seconds between in-epoch progress lines with time estimates")
    initial = parser.parse_args(argv)
    if initial.pause is not None:
        if not initial.pause.is_dir():
            parser.error(f"Run directory does not exist: {initial.pause}")
        (initial.pause / "PAUSE").touch(exist_ok=True)
        print(f"Pause requested for {initial.pause}. The trainer will save and exit at the next epoch boundary.",
              flush=True)
        return
    saved = None
    if initial.resume:
        saved = torch.load(initial.resume / "latest.pt", map_location="cpu", weights_only=True)
        saved["settings"].setdefault("mask_augment", 0.0)
        parser.set_defaults(**saved["settings"], data=Path(saved["data"]), epochs=saved["epochs"],
                            workers=saved["workers"])
    args = parser.parse_args(argv)
    if args.device is None:
        args.device = default_device()
    if args.data_pipeline is None:
        args.data_pipeline = "gpu" if str(args.device).startswith("cuda") else "cpu"
    if args.data_pipeline == "gpu" and not str(args.device).startswith("cuda"):
        parser.error("--data-pipeline gpu needs a CUDA device")
    if min(args.epochs, args.batch_size, args.horizon, args.steps, *args.pool_grid) < 1 or args.workers < 0:
        parser.error("epochs, batch size, horizon and steps must be positive, workers nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    if not 0 <= args.mask_augment <= 1:
        parser.error("--mask-augment must be in [0, 1]")
    if args.pause_after is not None and args.pause_after < 1:
        parser.error("--pause-after must be a positive epoch number")
    if (args.train_trials is None) != (args.val_trials is None):
        parser.error("supply --train-trials and --val-trials together")
    train_ids, val_ids = args.train_trials, args.val_trials
    test_ids = []
    if args.split:
        if train_ids is not None or saved:
            parser.error("use --split on a new run without explicit trial lists")
        split = json.loads(args.split.read_text(encoding="utf-8"))
        train_ids, val_ids, test_ids = split["train_trials"], split["val_trials"], split.get("test_trials", [])
    elif saved:
        if train_ids is not None:
            parser.error("resumed runs use their saved trial split")
        train_ids, val_ids, test_ids = (saved["current"][k] for k in ("train_trials", "val_trials", "test_trials"))
    elif train_ids is None:
        train_ids, val_ids = split_trials(args.data, seed=args.seed)
    all_ids = train_ids + val_ids + test_ids
    if not train_ids or not val_ids or len(set(all_ids)) != len(all_ids):
        parser.error("need disjoint trial IDs and nonempty training and validation splits")
    for trial in all_ids:
        if not (args.data / f"trial_{trial:02d}" / "data_log.json").is_file():
            parser.error(f"missing data_log.json for trial {trial} in {args.data}")

    settings = {key: getattr(args, key) for key in ("encoder", "batch_size", "horizon", "steps", "lr", "seed",
                                                    "mask_augment", "pool_grid")}
    if saved and "pool_grid" not in saved["settings"]:
        saved["settings"]["pool_grid"] = [2, 4]   # runs from before the option existed
    if saved and settings != saved["settings"]:
        parser.error("model, batch size, learning rate, seed and augmentation must agree with the saved run")
    run = args.resume or args.out or Path(__file__).resolve().parent / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if not saved:
        run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    image_size = DINO_IMAGE_SIZE if args.encoder == "dinov2" else IMAGE_SIZE
    train, val = create_dataloaders(args.data, train_trials=train_ids, val_trials=val_ids, image_size=image_size,
                                    batch_size=args.batch_size,
                                    num_workers=args.workers if args.data_pipeline == "cpu" else 0,
                                    normalize_actions=False, action_horizon=args.horizon, persistent_workers=False,
                                    mask_augment=args.mask_augment)
    for loader, requested in ((train, train_ids), (val, val_ids)):
        if {t["trial_number"] for t in loader.dataset.trials} != set(requested):
            raise ValueError("A requested trial has no usable training frames")
        loader.worker_init_fn = ignore_worker_interrupt
    model_config = dict(horizon=args.horizon, feature_dim=64, encoder_type=args.encoder)
    if list(args.pool_grid) != [2, 4]:
        model_config["pool_grid"] = list(args.pool_grid)
    if args.encoder == "dinov2":
        model_config["backbone_revision"] = MODEL_REVISION
    model = FlowActionModel(**model_config).to(args.device)
    optimizer = torch.optim.AdamW(model.learned_layers().parameters(), lr=args.lr)
    policy_config = dict(**training_action_limits(train.dataset), sampling_steps=args.steps)
    stats = train.dataset.get_stats()
    policy = FlowMatchingPolicy(model, stats, **policy_config)

    print(f"Run: {run} | encoder: {args.encoder} | device: {args.device} | data: {args.data_pipeline} | "
          f"mask augmentation: {args.mask_augment:g} | pool grid: {args.pool_grid[0]}x{args.pool_grid[1]}", flush=True)
    augment = None
    if args.data_pipeline == "gpu":
        from gpu_data import BatchSource, GPUAugment, GPUFrames
        train_frames = GPUFrames(train.dataset, args.device, with_mask=args.mask_augment > 0)
        val_frames = GPUFrames(val.dataset, args.device)
        augment = GPUAugment(args.mask_augment, args.device, seed=args.seed)
        val = BatchSource(val_frames, args.batch_size, cpu_labels=True)
    history = saved["history"] if saved else []
    best = saved["best"] if saved else None
    if saved:
        model.learned_layers().load_state_dict(saved["current"]["model"])
        optimizer.load_state_dict(saved["optimizer"])
        save_checkpoint(run / "best.pt", best)
        write_metrics(run, history)
    if args.epochs <= len(history):
        print(f"Already completed {len(history)} epochs. Increase --epochs to continue.")
        return
    if args.pause_after is not None and args.pause_after <= len(history):
        parser.error("--pause-after must follow the last saved epoch")
    pause_file = run / "PAUSE"
    pause_requested = False

    def request_pause(signum, frame):
        nonlocal pause_requested
        if pause_requested:
            raise KeyboardInterrupt
        pause_requested = True
        print("Pause requested. Finishing the current epoch and saving the optimizer.", flush=True)

    previous_handler = signal.signal(signal.SIGINT, request_pause)
    try:
        for epoch in range(len(history) + 1, args.epochs + 1):
            if pause_requested or pause_file.exists():
                if history:
                    pause_file.unlink(missing_ok=True)
                    print(f"Paused before epoch {epoch}. Resume with --resume \"{run}\".", flush=True)
                    break
                print("Saving the first complete epoch before exiting.", flush=True)
                pause_requested = True
            started = time.monotonic()
            # An epoch owns its shuffle, worker augmentation and flow noise seeds, including after restart.
            epoch_seed = args.seed + epoch - 1
            random.seed(epoch_seed)
            np.random.seed(epoch_seed % 2**32)
            torch.manual_seed(epoch_seed)
            progress = Progress(epoch, args.epochs, history, args.progress_seconds)
            if args.data_pipeline == "gpu":
                augment.reseed(epoch_seed)
                order = torch.Generator().manual_seed(epoch_seed)
                batches = train_frames.batches(args.batch_size, shuffle=True, generator=order, augment=augment)
                train_loss = train_epoch_batches(batches, math.ceil(len(train_frames) / args.batch_size),
                                                 len(train_frames), model, optimizer, policy, args.device, progress)
            else:
                train_loss = train_epoch(train, model, optimizer, policy, args.device, progress)
            model.eval()
            predicted, reference = replay_actions(policy, val, seed=args.seed)
            metrics = action_errors(predicted, reference)
            metrics.update(epoch=epoch, train_loss=train_loss, seconds=round(time.monotonic() - started, 2))
            current = dict(model=model.learned_layers().state_dict(), model_config=model_config,
                           policy_config=policy_config, stats=stats, action_keys=ACTION_KEYS,
                           train_trials=train_ids, val_trials=val_ids, test_trials=test_ids,
                           seed=args.seed, mask_augment=args.mask_augment, epoch=epoch, metrics=metrics)
            improved = best is None or metrics["mae"] < best["metrics"]["mae"]
            if improved:
                best = deepcopy(current)
            history.append(metrics)
            save_checkpoint(run / "latest.pt", dict(current=current, best=best, optimizer=optimizer.state_dict(),
                            settings=settings, data=str(args.data.resolve()), epochs=args.epochs,
                            workers=args.workers, history=history))
            if improved:
                save_checkpoint(run / "best.pt", best)
            write_metrics(run, history)
            minutes_left = (args.epochs - epoch) * metrics["seconds"] / 60
            print(f"{json.dumps(metrics)} | about {minutes_left:.1f} min left "
                  f"(pause: Ctrl+C or `python train.py --pause {run}`)", flush=True)
            if pause_requested or pause_file.exists() or epoch == args.pause_after:
                pause_file.unlink(missing_ok=True)
                print(f"Paused after epoch {epoch}. Resume with --resume \"{run}\".", flush=True)
                break
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    print(f"Best checkpoint: {run / 'best.pt'} (epoch {best['epoch']}, validation MAE {best['metrics']['mae']:.4f} m/s)")


def write_metrics(run, history):
    temporary = run / "metrics.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row) + "\n" for row in history), encoding="utf-8")
    temporary.replace(run / "metrics.jsonl")


class Progress:
    """In-epoch progress lines with time estimates for this epoch and the whole run."""

    def __init__(self, epoch, epochs, history, every_seconds):
        self.epoch, self.epochs, self.every = epoch, epochs, every_seconds
        self.started = self.last = time.monotonic()
        # Validation time per epoch, from earlier epochs when known (epoch seconds include it).
        self.previous_epoch = history[-1]["seconds"] if history and "seconds" in history[-1] else None

    def update(self, done, total, loss):
        now = time.monotonic()
        if now - self.last < self.every and done < total:
            return
        self.last = now
        elapsed = now - self.started
        rate = done / elapsed
        epoch_left = (total - done) / rate
        per_epoch = self.previous_epoch or total / rate * 1.1     # about 10% extra for validation
        run_left = epoch_left + (self.epochs - self.epoch) * per_epoch
        print(f"  epoch {self.epoch}/{self.epochs} batch {done}/{total} | loss {loss:.4f} | {rate:.1f} batch/s | "
              f"epoch {_clock(epoch_left)} left | run {_clock(run_left)} left", flush=True)


def _clock(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m{seconds % 60:02d}s"


def train_epoch_batches(batches, n_batches, n_samples, model, optimizer, policy, device, progress=None):
    model.train()
    loss_sum = 0.0
    for done, batch in enumerate(batches, 1):
        images = batch["observation"].to(device, non_blocking=True)
        expert = batch["action_sequence"][:, :, :2].to(device) / policy.action_scale
        optimizer.zero_grad(set_to_none=True)
        loss = flow_loss(model, images, expert)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(images)
        if progress is not None:
            progress.update(done, n_batches, loss_sum / min(done * len(images), n_samples))
    return loss_sum / n_samples


def train_epoch(train, model, optimizer, policy, device, progress=None):
    return train_epoch_batches(train, len(train), len(train.dataset), model, optimizer, policy, device, progress)


if __name__ == "__main__":
    main()
