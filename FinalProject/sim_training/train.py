"""Train pole-flow models with sim data. Reuses pole_flow.py (model, loss, augmentation, loader,
split) by import; checkpoints keep pole_flow's format, so player.py / pole_flow.py can load them.

    python -m sim_training.train pretrain --sim sim_v1 --out sim-pretrain-s0 --epochs 12
    python -m sim_training.train finetune --init sim-pretrain-s0 --out sim-then-real-s0
    python -m sim_training.train realonly --out real-only-s0
    python -m sim_training.train cotrain --sim sim_v1 --real-frac 0.3 --out cotrain-s0
    python -m sim_training.train test --checkpoint sim_training/checkpoints/sim-then-real-s0/model.pt
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import pole_flow as pf

HERE = Path(__file__).resolve().parent
CKPT = HERE / "checkpoints"
DATA = HERE / "data"


def real_trials(real_dir):
    trials = pf.all_trials(real_dir)
    held = set(pf.SPLIT["val"]) | set(pf.SPLIT["test"])
    return [t for t in trials if t not in held], [t for t in pf.SPLIT["val"] if t in trials], [t for t in pf.SPLIT["test"] if t in trials]


def stack(parts):
    return [torch.cat([p[i] for p in parts]) for i in range(5)]


def load_dir(data_dir, trials=None, chunk=100):
    """pole_flow.load_split in chunks (lower peak RAM), cached as a .pt next to the data."""
    data_dir = Path(data_dir)
    trials = sorted(trials if trials is not None else pf.all_trials(data_dir))
    keep = []
    for t in trials:                         # sim flights carry an outcome; drop ones that did not finish
        meta = pf.trial_path(data_dir, t) / "metadata.json"
        outcome = json.loads(meta.read_text()).get("outcome") if meta.exists() else None
        if outcome in (None, "in_goal", "outside_goal"):
            keep.append(t)
    if len(keep) < len(trials):
        print(f"load_dir: skipped {len(trials) - len(keep)} unfinished sim flights", flush=True)
    trials = keep
    key = f"{len(trials)}_{trials[0]}_{trials[-1]}_{sum(trials)}" if trials else "empty"
    cache = data_dir / f"_cache_{key}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    parts = [pf.load_split(trials[i:i + chunk], data_dir) for i in range(0, len(trials), chunk)]
    data = stack(parts)
    torch.save(data, cache)
    return data


def run(args, data, val, init=None, tag=""):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = [x.to(dev) for x in data]
    val = [x.to(dev) for x in val]
    n = data[0].shape[0]
    torch.manual_seed(args.seed)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    model, ema = pf.PoleFlow().to(dev), pf.PoleFlow().to(dev)
    if init is not None:
        model.load_state_dict(torch.load(init, map_location=dev, weights_only=False)["model"])
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, args.epochs * (n // args.batch))
    warm = 300 if init is None else 50
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    out = CKPT / args.out
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "metrics.jsonl", "w")
    print(f"[{args.out}] {n} frames, {args.epochs} epochs, lr {args.lr}, init {init}", flush=True)
    step, best = 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        tot = 0.0
        for i in range(0, n - args.batch + 1, args.batch):
            j = perm[i:i + args.batch]
            hist, y, side, act, pmap = pf.augment(*(d[j] for d in data), g)
            loss = pf.flow_loss(model, pf.cond_vector(hist, y, side, pmap), act, g)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                dcy = min(0.999, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(dcy).add_(pm, alpha=1 - dcy)
            tot += loss.item()
        vl = pf.validate(ema, val, dev)
        rec = dict(epoch=epoch, train_loss=round(tot / max(1, n // args.batch), 4), **vl)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    torch.save(dict(model=ema.state_dict(),
                    config=dict(HISTORY=pf.HISTORY, HORIZON=pf.HORIZON, use_map=False, LAG=pf.LAG, split=pf.SPLIT,
                                epochs=args.epochs, lr=args.lr, init=str(init) if init else None, recipe=tag,
                                sim=getattr(args, "sim", None), real=str(getattr(args, "real", "")))),
               out / "model.pt")
    print(f"saved {out / 'model.pt'}", flush=True)
    return out / "model.pt"


@torch.no_grad()
def test(checkpoint, real_dir):
    """Held-out test trials with the pilot's side (as pole_flow.evaluate): direction when pressed,
    full-strength dodges in encounters; plus val metrics."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = pf.load_model(checkpoint, dev)
    _, val_t, test_t = real_trials(real_dir)
    val = [x.to(dev) for x in pf.load_split(val_t, real_dir)]
    res = dict(checkpoint=str(checkpoint), **pf.validate(model, val, dev))
    dirs, dodges = [], []
    for t in test_t:
        hist, y, side, act, pmap = pf.load_split([t], real_dir)
        g = torch.Generator(device=dev).manual_seed(0)
        pred = model.sample(pf.cond_vector(hist.to(dev), y.to(dev), side.to(dev), pmap.to(dev)), 8, g).cpu() * pf.VMAX
        first, truth = pred[:, :4, 1].mean(1), act[:, :4, 1].mean(1) * pf.VMAX
        pressed = truth.abs() > 0.05
        dirs.append(float(((first.sign() == truth.sign()) & pressed).sum() / max(1, pressed.sum())))
        enc = side != 0
        if enc.any():
            dodges.append(float((first[enc].abs() > 0.15).float().mean()))
    res.update(test_dir_when_pressed=round(float(np.mean(dirs)), 3), test_full_dodge=round(float(np.mean(dodges)), 3))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("pretrain", "finetune", "realonly", "cotrain", "test"))
    p.add_argument("--sim", default="sim_v1")
    p.add_argument("--real", type=Path, default=pf.ROOT / "il_dataset")
    p.add_argument("--init", default=None, help="checkpoint folder name in sim_training/checkpoints")
    p.add_argument("--out", default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--real-frac", type=float, default=0.3, help="cotrain: share of real frames in the data")
    args = p.parse_args()
    train_t, val_t, _ = real_trials(args.real)
    val = pf.load_split(val_t, args.real)
    if args.mode == "test":
        print(json.dumps(test(args.checkpoint, args.real)))
        return
    if args.mode == "pretrain":
        data = load_dir(DATA / args.sim)
        args.epochs, args.lr = args.epochs or 12, args.lr or 1e-3
        ck = run(args, data, val, tag="sim-pretrain")
    elif args.mode == "finetune":
        data = pf.load_split(train_t, args.real)
        args.epochs, args.lr = args.epochs or 30, args.lr or 3e-4
        ck = run(args, data, val, init=CKPT / args.init / "model.pt", tag="sim-then-real")
    elif args.mode == "cotrain":
        sim = load_dir(DATA / args.sim)
        real = pf.load_split(train_t, args.real)
        reps = max(1, round(args.real_frac * sim[0].shape[0] / ((1 - args.real_frac) * real[0].shape[0])))
        data = stack([sim] + [real] * reps)
        print(f"cotrain: sim {sim[0].shape[0]} + real {real[0].shape[0]} x{reps}", flush=True)
        args.epochs, args.lr = args.epochs or 12, args.lr or 1e-3
        ck = run(args, data, val, tag=f"cotrain real x{reps}")
    else:
        data = pf.load_split(train_t, args.real)
        args.epochs, args.lr = args.epochs or 60, args.lr or 1e-3
        ck = run(args, data, val, tag="real-only")
    res = test(ck, args.real)
    (CKPT / args.out / "test.json").write_text(json.dumps(res, indent=1))
    print("TEST", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
