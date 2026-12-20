"""
pole_flow.py - side-conditioned flow-matching policy on pole features (the "rule picks the side,
learning flies the pass" hybrid from reports/Hybrid rule and learned drone control.md).

Inputs per decision
    pole profile now, 3 and 6 frames ago (pole_features.py, 3 x 32 numbers)
    lateral position y (m, + = left, relative to the start / centre line)
    side command one-hot: right / none / left
Output
    the next HORIZON commands (vx, vy), flow matching, Euler sampling.

Side labels (training, from the pilot's own runs): an "encounter" is a stretch of frames in which a
near pole (base >= NEAR_BASE) overlaps the hold strips 4..11. Its side is the sign of the pilot's net
lateral key presses over that stretch (none if under SIDE_MIN_S seconds of net press). Outside
encounters the side is "none". In flight the rule (rule_policy.py) gives the side with the same
encounter definition, so training and flight condition on the same thing.

Augmentation (every batch): left-right mirror (profile reversed, y, side and vy negated), missed
strips, speckle strips, a whole frame's mask dropped, pole size jitter, position noise and drift.
Images are not augmented here because the model never sees pixels; mask robustness is what matters.

Training uses real recorded trials only (il_dataset); the simulator is for evaluation only.

    python pole_flow.py train --out checkpoints/pole-flow
    python pole_flow.py eval  --checkpoint checkpoints/pole-flow/model.pt
    python pole_flow.py sim   --checkpoint checkpoints/pole-flow/model.pt [--guard] --results runs/simulation/pole-flow.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from augmentation.augment import pole_mask_hsv
from pole_features import BINS, DEMO_RATE_HZ, FEATURES, mask_features, trial_path
from pole_map import MAP_FEATURES, NEAREST, SLOT, map_features, track_positions
from rule_policy import RulePolicy, choose_side, near_runs
from safety_filter import PoleTracker

ROOT = Path(__file__).resolve().parent
HISTORY = (0, 3, 6)
HORIZON = 16
LAG = 3
NEAR_BASE = 0.6
HOLD = (4, 11)
SIDE_MIN_S = 0.25
VMAX = 0.2
COND = len(HISTORY) * FEATURES + 1 + 3
SPLIT = dict(
    val=[1, 14, 23, 29, 44, 60, 67, 72, 80, 88, 95, 101],
    test=[13, 24, 36, 38, 43, 58, 65, 75, 83, 91, 98, 104],
)


# ----------------------------------------------------------------------------- data
def encounters(feats):
    """Boolean per frame: a near pole overlaps the hold strips."""
    out = np.zeros(len(feats), bool)
    for i, f in enumerate(feats):
        runs = near_runs(f[:BINS], f[BINS:], NEAR_BASE)
        out[i] = any(r[0] <= HOLD[1] and r[1] >= HOLD[0] for r in runs)
    return out


def hindsight_sides(feats, vy, rate=20.0, bridge=2):
    """Side per frame (+1 left, -1 right, 0 none) from the pilot's net key presses per encounter."""
    enc = encounters(feats)
    side = np.zeros(len(feats), np.int64)
    i, n = 0, len(enc)
    while i < n:
        if not enc[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and (enc[j + 1] or (j + 1 + bridge < n and enc[j + 1:j + 2 + bridge].any())):
            j += 1
        net = float(np.sum(np.sign(vy[i:j + 1]))) / rate          # seconds of net press, + = left
        if abs(net) >= SIDE_MIN_S:
            side[i:j + 1] = 1 if net > 0 else -1
        i = j + 1
    return side


def load_trial(t, data_dir, use_map=False):
    d = trial_path(data_dir, t)
    feats = np.load(d / "pole_features.npy")
    log = json.loads((d / "data_log.json").read_text())
    act = np.array([e["action"][:2] for e in log], np.float32)
    _, y = track_positions(log)
    pmap = np.load(d / "pole_map.npy") if use_map else np.zeros((len(log), 0), np.float32)
    side = hindsight_sides(feats, act[:, 1])
    start = int(np.argmax((act[:, 0] > 0) | (act[:, 1] != 0)))     # skip the takeoff hover
    n = len(log)
    rows = []
    for i in range(start, n):
        hist = np.concatenate([feats[max(i - h, 0)] for h in HISTORY])
        idx = np.minimum(np.arange(i + LAG, i + LAG + HORIZON), n - 1)
        rows.append((hist, y[i], side[i], act[idx] / VMAX, pmap[i]))
    return rows


def load_split(trials, data_dir, use_map=False):
    rows = [r for t in trials for r in load_trial(t, data_dir, use_map)]
    hist = torch.tensor(np.stack([r[0] for r in rows]))
    y = torch.tensor(np.array([r[1] for r in rows], np.float32))
    side = torch.tensor(np.array([r[2] for r in rows]))
    act = torch.tensor(np.stack([r[3] for r in rows]))
    pmap = torch.tensor(np.stack([r[4] for r in rows]))        # zero columns when the map is off
    return hist, y, side, act, pmap


def all_trials(data_dir):
    return sorted(int(p.name.split("_")[1]) for p in Path(data_dir).iterdir()
                  if p.is_dir() and p.name.startswith("trial_") and (p / "pole_features.npy").exists())


# ----------------------------------------------------------------------------- augmentation
def mirror_hist(hist):
    h = hist.view(hist.shape[0], len(HISTORY), 2, BINS)
    return h.flip(-1).reshape(hist.shape)


def augment(hist, y, side, act, pmap, g):
    b = hist.shape[0]
    dev = hist.device
    flip = torch.rand(b, generator=g, device=dev) < 0.5
    hist = torch.where(flip[:, None], mirror_hist(hist), hist)
    y = torch.where(flip, -y, y)
    side = torch.where(flip, -side, side)
    act = act.clone()
    act[..., 1] = torch.where(flip[:, None], -act[..., 1], act[..., 1])

    h = hist.view(b, len(HISTORY), 2, BINS).clone()
    cov, base = h[:, :, 0], h[:, :, 1]
    # missed strips (mask holes)
    miss = torch.rand(cov.shape, generator=g, device=dev) < 0.03
    cov[miss] = 0
    base[miss] = 0
    # speckle strips (false positives from analog glitches)
    speck = (torch.rand(cov.shape, generator=g, device=dev) < 0.015) & (cov == 0)
    cov[speck] = 0.06 + 0.1 * torch.rand(int(speck.sum()), generator=g, device=dev)
    base[speck] = torch.rand(int(speck.sum()), generator=g, device=dev)
    # size jitter on real poles
    present = cov > 0
    cov.mul_(1 + 0.15 * (2 * torch.rand(cov.shape, generator=g, device=dev) - 1))
    base.add_(0.02 * torch.randn(base.shape, generator=g, device=dev) * present)
    base.clamp_(0, 1)
    cov.clamp_(0, 1)
    # a whole frame's mask dropped
    drop = torch.rand(b, len(HISTORY), generator=g, device=dev) < 0.03
    h[drop] = 0
    hist = h.reshape(b, -1)
    # flow-deck position error: noise + per-sample drift
    y = y + 0.03 * torch.randn(b, generator=g, device=dev) + 0.05 * (2 * torch.rand(b, generator=g, device=dev) - 1)
    if pmap.shape[1]:
        pmap = augment_map(pmap, flip, g)
    return hist, y, side, act, pmap


def augment_map(pmap, flip, g):
    """Remembered poles: mirrored with the image; range and position error like the real tracker's; poles missed."""
    b, dev = pmap.shape[0], pmap.device
    m = pmap.view(b, NEAREST, SLOT).clone()
    m[..., 1] = torch.where(flip[:, None], -m[..., 1], m[..., 1])
    m[..., :2] *= 1 + 0.12 * torch.randn(b, NEAREST, 1, generator=g, device=dev).clamp(-2, 2)
    m[..., :2] += 0.04 * torch.randn(b, NEAREST, 2, generator=g, device=dev)
    lost = torch.rand(b, NEAREST, generator=g, device=dev) < 0.1
    lost |= torch.rand(b, 1, generator=g, device=dev) < 0.05          # whole map lost
    m = m * ((m[..., 2] > 0) & ~lost)[..., None]
    order = torch.argsort(m[..., 2], dim=1, descending=True, stable=True)     # filled slots first, as in flight
    return torch.gather(m, 1, order[..., None].expand(-1, -1, SLOT)).reshape(b, -1)


# ----------------------------------------------------------------------------- model
def cond_vector(hist, y, side, pmap=None):
    onehot = nn.functional.one_hot(side + 1, 3).float()
    parts = [hist, y[:, None], onehot]
    return torch.cat(parts if pmap is None else parts + [pmap], 1)


class TimeEmbed(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(1000), dim // 2)))

    def forward(self, t):
        a = t[:, None] * self.freq[None]
        return torch.cat([a.sin(), a.cos()], 1)


class PoleFlow(nn.Module):
    def __init__(self, width=256, cond_width=128, use_map=False):
        super().__init__()
        self.use_map = use_map
        self.cond = nn.Sequential(nn.Linear(COND + (MAP_FEATURES if use_map else 0), cond_width), nn.SiLU(), nn.Linear(cond_width, cond_width))
        self.time = TimeEmbed()
        self.net = nn.Sequential(
            nn.Linear(HORIZON * 2 + cond_width + 32, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, HORIZON * 2))

    def forward(self, xt, t, c):
        return self.net(torch.cat([xt.flatten(1), self.cond(c), self.time(t)], 1)).view(-1, HORIZON, 2)

    @torch.no_grad()
    def sample(self, c, steps=8, generator=None):
        x = torch.randn(c.shape[0], HORIZON, 2, generator=generator, device=c.device)
        cc = self.cond(c)
        for k in range(steps):
            t = torch.full((c.shape[0],), k / steps, device=c.device)
            v = self.net(torch.cat([x.flatten(1), cc, self.time(t)], 1)).view(-1, HORIZON, 2)
            x = x + v / steps
        return x


def flow_loss(model, c, act, g):
    x0 = torch.randn(act.shape, generator=g, device=act.device)
    t = torch.rand(act.shape[0], generator=g, device=act.device)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * act
    return ((model(xt, t, c) - (act - x0)) ** 2).mean()


# ----------------------------------------------------------------------------- train / eval
def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trials = all_trials(args.data)
    held = set(SPLIT["val"]) | set(SPLIT["test"])
    train_t = [t for t in trials if t not in held]
    data = [x.to(dev) for x in load_split(train_t, args.data, args.map)]
    val = [x.to(dev) for x in load_split([t for t in SPLIT["val"] if t in trials], args.data, args.map)]
    n = data[0].shape[0]
    side_counts = torch.bincount(data[2] + 1, minlength=3).tolist()
    print(f"train {len(train_t)} trials, {n} frames (side right/none/left {side_counts}); val {val[0].shape[0]} frames")
    torch.manual_seed(args.seed)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    model = PoleFlow(use_map=args.map).to(dev)
    ema = PoleFlow(use_map=args.map).to(dev)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (n // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "metrics.jsonl", "w")
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        tot = 0.0
        for i in range(0, n - args.batch + 1, args.batch):
            j = perm[i:i + args.batch]
            hist, y, side, act, pmap = augment(*(d[j] for d in data), g)
            loss = flow_loss(model, cond_vector(hist, y, side, pmap), act, g)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                d = min(0.999, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm, alpha=1 - d)
            tot += loss.item()
        vl = validate(ema, val, dev)
        rec = dict(epoch=epoch, train_loss=tot / max(1, n // args.batch), **vl)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if epoch % 5 == 0 or epoch == 1:
            print(json.dumps(rec))
    torch.save(dict(model=ema.state_dict(), config=dict(HISTORY=HISTORY, HORIZON=HORIZON, use_map=args.map, LAG=LAG, split=SPLIT,
                                                         train_trials=train_t, epochs=args.epochs)), out / "model.pt")
    print(f"saved {out / 'model.pt'}")


@torch.no_grad()
def validate(model, val, dev, steps=8):
    model.eval()
    hist, y, side, act, pmap = val
    g = torch.Generator(device=dev).manual_seed(0)
    pred = model.sample(cond_vector(hist, y, side, pmap), steps, g)
    mae = (pred - act).abs().mean().item() * VMAX
    first = pred[:, :4, 1].mean(1) * VMAX
    truth = act[:, :4, 1].mean(1) * VMAX
    pressed = truth.abs() > 0.05
    agree = ((first.sign() == truth.sign()) & pressed).sum().item() / max(1, pressed.sum().item())
    return dict(val_mae=round(mae, 4), val_dir_when_pressed=round(agree, 3))


def load_model(path, dev):
    saved = torch.load(path, map_location=dev, weights_only=False)
    m = PoleFlow(use_map=saved["config"].get("use_map", False)).to(dev)
    m.load_state_dict(saved["model"])
    m.eval()
    return m


@torch.no_grad()
def evaluate(args):
    """Held-out test trials. Two side sources: the pilot's hindsight side and the rule's side."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, dev)
    rule = RulePolicy()
    rows = []
    for t in [t for t in SPLIT["test"] if t in all_trials(args.data)]:
        hist, y, side, act, pmap = load_split([t], args.data, model.use_map)
        rule_side = torch.tensor([rule_side_for(h[:FEATURES].numpy(), float(yy)) for h, yy in zip(hist, y)])
        for name, s in (("pilot side", side), ("rule side", rule_side)):
            g = torch.Generator(device=dev).manual_seed(0)
            pred = model.sample(cond_vector(hist.to(dev), y.to(dev), s.to(dev), pmap.to(dev)), 8, g).cpu() * VMAX
            first, truth = pred[:, :4, 1].mean(1), act[:, :4, 1].mean(1) * VMAX
            pressed = truth.abs() > 0.05
            enc = side != 0
            rows.append(dict(trial=t, source=name,
                             dir_when_pressed=float(((first.sign() == truth.sign()) & pressed).sum() / max(1, pressed.sum())),
                             full_dodge_in_encounters=float((first[enc].abs() > 0.15).float().mean()) if enc.any() else float("nan"),
                             side_agree=float((s[enc] == side[enc]).float().mean()) if enc.any() else float("nan")))
    for name in ("pilot side", "rule side"):
        r = [x for x in rows if x["source"] == name]
        print(f"{name:10}: direction right when pilot pressed {np.mean([x['dir_when_pressed'] for x in r]):.0%} | "
              f"full-strength dodge in encounters {np.nanmean([x['full_dodge_in_encounters'] for x in r]):.0%} | "
              f"side agrees with pilot {np.nanmean([x['side_agree'] for x in r]):.0%}")


def rule_side_for(feat, y):
    cov, base = feat[:BINS], feat[BINS:]
    runs = near_runs(cov, base, NEAR_BASE)
    zone = [r for r in runs if r[0] <= HOLD[1] and r[1] >= HOLD[0]]
    if not zone:
        return 0
    return choose_side(runs, max(zone, key=lambda r: r[2]), y)[0]


# ----------------------------------------------------------------------------- flight
class PoleFlowPolicy:
    """Rule latches the side per encounter; the flow model flies it. Optional guard: while the rule is
    dodging a close blocking pole, a learned vy that is not clearly on the rule's side is replaced."""

    def __init__(self, checkpoint, color="blue", guard=False, execute=4, device=None, steps=8, samples=1,
                 commit=False, commit_vy=0.12, hold_frames=8):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = load_model(checkpoint, self.dev)
        self.rule = RulePolicy(color=color)
        self.guard, self.execute, self.steps, self.samples = guard, execute, steps, samples
        # commit: while a side is latched the model sets how hard to slide, never which way; the latch is
        # held `hold_frames` after the encounter ends so neighbouring poles cannot flip it
        self.commit, self.commit_vy, self.hold_frames = commit, commit_vy, hold_frames
        self.stats = {"crop_top": 110}
        self.reset()

    def reset(self, seed=0):
        self.rule.reset()
        self.tracker = PoleTracker() if self.model.use_map else None
        self.x = 0.0
        self.hist = []
        self.side = 0
        self.plan, self.k = None, 0
        self.g = torch.Generator(device=self.dev).manual_seed(int(seed or 0))
        self.y = 0.0
        self.overrides = 0
        self.off_enc = 0
        self.frames = 0

    def observe_state(self, x, y):
        self.x, self.y = float(x), float(y)
        self.rule.observe_state(x, y)

    def plan_frame(self, frame_bgr, generator=None, noise=None):
        if self.tracker is None:
            feat = self.rule.features(frame_bgr)
        else:
            mask = pole_mask_hsv(frame_bgr[110:] if frame_bgr.shape[0] == 480 else frame_bgr, self.rule.color)
            feat = mask_features(mask)
            self.tracker.update(mask, self.x, self.y)
        rule_vy, info = self.rule.decide(feat, self.y)
        self.hist.append(feat)
        self.hist = self.hist[-(max(HISTORY) + 1):]
        # side latch: same encounter definition as training
        runs = near_runs(feat[:BINS], feat[BINS:], NEAR_BASE)
        in_enc = any(r[0] <= HOLD[1] and r[1] >= HOLD[0] for r in runs)
        new_side = self.side
        if info["mode"] in ("dodge", "commit"):
            new_side = 1 if rule_vy > 0 else -1
        elif in_enc and self.side == 0:
            new_side = rule_side_for(feat, self.y)
        elif not in_enc:
            self.off_enc += 1
            if not self.commit or self.off_enc > self.hold_frames:
                new_side = 0
        if in_enc:
            self.off_enc = 0
        replan = self.plan is None or self.k >= self.execute or new_side != self.side
        self.side = new_side
        if replan:
            hist = np.concatenate([self.hist[max(len(self.hist) - 1 - h, 0)] for h in HISTORY])
            c = cond_vector(torch.tensor(hist[None], device=self.dev), torch.tensor([self.y], device=self.dev),
                            torch.tensor([self.side], device=self.dev),
                            None if self.tracker is None else
                            torch.tensor(map_features(self.tracker, self.x, self.y)[None], device=self.dev))
            plans = self.model.sample(c.expand(self.samples, -1), self.steps, self.g).cpu().numpy() * VMAX
            pick = 0
            if self.side != 0 and self.samples > 1:   # decisive: the plan that commits hardest to the side
                pick = int(np.argmax(self.side * plans[:, :4, 1].mean(1)))
            self.plan = plans[pick]
            self.k = 0
        vx, vy = self.plan[self.k]
        self.k += 1
        self.frames += 1
        if self.guard and info["mode"] in ("dodge", "commit") and np.sign(vy) != np.sign(rule_vy) or \
                (self.guard and info["mode"] in ("dodge", "commit") and abs(vy) < 0.1):
            vy = rule_vy
            self.overrides += 1
        if self.commit and self.side != 0 and self.side * vy < self.commit_vy:
            vy = self.side * self.commit_vy
            self.overrides += 1
        return np.array([[float(np.clip(vx, 0, VMAX)), float(np.clip(vy, -VMAX, VMAX)), 0, 0]], np.float32)


class LivePoleFlow:
    """Real-flight adapter for PoleFlowPolicy. The camera thread calls plan_frame on every frame and the
    radio thread calls observe_xy on every log packet, so this
    - steps the plan at `rate` Hz (what training and sim assume), repeating the last command in between,
    - reports position relative to where navigation began (training used y relative to the start),
    - resets the policy at begin(), so the ground warm-up and takeoff hover leave no history or side latch."""

    def __init__(self, policy, rate=DEMO_RATE_HZ):
        from threading import Lock
        self.policy, self.period, self.lock = policy, 1.0 / rate, Lock()
        self.stats = policy.stats
        self.raw = (0.0, 0.0)
        self.origin = None
        self.command, self.next_t = None, 0.0
        self.trace = []
        self.latest = None     # the most recent step's record, on the ground too (read by the live window)

    def observe_xy(self, x, y):
        self.raw = (float(x), float(y))
        if self.origin is not None:
            self.policy.observe_state(self.raw[0] - self.origin[0], self.raw[1] - self.origin[1])

    def begin(self):
        with self.lock:
            self.policy.reset()
            self.origin = self.raw
            self.policy.observe_state(0.0, 0.0)
            self.command = None
        print(f"pole-flow: navigation origin y = {self.origin[1]:+.3f} m")

    def plan_frame(self, frame_bgr):
        with self.lock:
            now = time.perf_counter()
            if self.command is None or now >= self.next_t:
                self.command = self.policy.plan_frame(frame_bgr)
                self.latest = self._record(now)
                if self.origin is not None:      # the flight log keeps the navigation steps
                    self.trace.append(self.latest)
                self.next_t = now + self.period if self.command is None or now - self.next_t > self.period \
                    else self.next_t + self.period
            return self.command

    def _record(self, now):
        """One policy step: command, CBF request/output and pole map, the rule's side and mode."""
        navigating = self.origin is not None
        rec = {"t": now, "phase": "navigating" if navigating else "ground",
               "pos": [round(v - o, 3) for v, o in zip(self.raw, self.origin)] if navigating else None,
               "cmd": [round(float(v), 3) for v in np.asarray(self.command)[0, :2]]}
        if hasattr(self.policy, "cbf"):          # SafePolicy
            rec["cbf"] = {k: (v if not isinstance(v, float) or np.isfinite(v) else None)
                          for k, v in (self.policy.last or {}).items()}
        inner = getattr(self.policy, "policy", self.policy)
        if hasattr(inner, "side"):
            rec["side"] = int(inner.side) if inner.side is not None else 0
        mode = (getattr(inner, "last", None) or {}).get("mode")      # RulePolicy: dodge, commit, return, ...
        if mode:
            rec["mode"] = mode
        return rec


RULES = ("plain", "guard", "commit")   # how the rule combines with a model (--rules)


def is_pole_flow_checkpoint(path):
    """pole_flow.py checkpoints hold only `config` and `model`; flow-matching ones also carry `stats` etc."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    return isinstance(saved, dict) and {"config", "model"} <= saved.keys() and "stats" not in saved


def pole_policy_problem(model, rules, cbf):
    """Why these --model / --rules / --cbf values cannot fly, or None if they can."""
    if model == "rule":
        if rules != "plain":
            return "--rules sets how the rule combines with a model checkpoint; it does not apply to --model rule"
    elif not Path(model).is_file():
        return f"--model {model}: no such checkpoint (use a pole-flow model.pt, or --model rule)"
    elif not is_pole_flow_checkpoint(model):
        return (f"--model {model} is not a pole-flow checkpoint; "
                "fly older flow-matching checkpoints with player.py sim or replay")
    if cbf is not None and not (math.isfinite(cbf) and cbf >= 0):
        return "--cbf takes the guard-to-pole clearance in metres (0 or more)"
    return None


def build_pole_policy(model, rules="plain", cbf=None, color="blue", tracker="kf", device=None, samples=1):
    """The policy stack for --model / --rules / --cbf (check them with pole_policy_problem first).

    model "rule": the rule flies alone; otherwise a pole-flow checkpoint, combined with the rule per `rules`.
    cbf: guard-to-pole clearance in metres for the CBF safety filter, or None for no filter.
    Returns (policy to fly, inner rule or model policy)."""
    if model == "rule":
        inner = RulePolicy(color=color)
        inner.overrides = inner.frames = 0
    else:
        inner = PoleFlowPolicy(model, color=color, guard=rules == "guard", commit=rules == "commit",
                               device=device, samples=samples)
    if cbf is None:
        return inner, inner
    from safety_filter import SafePolicy
    return SafePolicy(inner, color=color, clearance=cbf, tracker=tracker), inner


SIM_POLE_RADIUS = 0.06     # simulation.py pole geometry (size=".06 .75")


def sim(args):
    from simulation import run_simulation
    import safety_filter
    safety_filter.POLE_RADIUS = SIM_POLE_RADIUS          # the sim's cylinders, not the real poles (read by the CBF)
    policy, inner = build_pole_policy(args.model, args.rules, args.cbf, args.color, args.tracker,
                                      samples=args.samples)
    args.checkpoint = Path(args.model)                   # run_simulation names videos and results after it
    report = run_simulation(args, policy)
    if args.cbf is not None:
        print(f"CBF changed {policy.interventions} of {policy.frames} commands")
    if args.rules != "plain":
        print(f"{args.rules} overrides: {inner.overrides} of {inner.frames} frames")
    return report


def add_policy_flags(parser):
    """--model / --rules / --cbf, shared by `pole_flow.py sim` and `player.py live`."""
    parser.add_argument("--model", required=True,
                        help="pole-flow checkpoint (model.pt), or `rule` to fly the rule policy alone")
    parser.add_argument("--rules", choices=RULES, default="plain",
                        help="how the rule combines with the model: plain = rule picks the side, model flies it; "
                             "guard = rule also overrides timid dodges; commit = never slide against the rule's "
                             "side (default plain; not with --model rule)")
    parser.add_argument("--cbf", type=float, metavar="CLEARANCE_M",
                        help="CBF safety filter with this guard-to-pole clearance in metres (omit for no filter)")
    parser.add_argument("--tracker", choices=("kf", "simple"), default="kf", help="pole memory for --cbf")


def main(argv=None):
    from simulation import LAYOUTS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--data", default=str(ROOT / "il_dataset"))
    tr.add_argument("--out", default=str(ROOT / "checkpoints" / "pole-flow"))
    tr.add_argument("--epochs", type=int, default=60)
    tr.add_argument("--batch", type=int, default=512)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--map", action="store_true", help="also give the model the remembered poles (pole_map.npy)")
    ev = sub.add_parser("eval")
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--data", default=str(ROOT / "il_dataset"))
    sm = sub.add_parser("sim")
    add_policy_flags(sm)
    sm.add_argument("--samples", type=int, default=1, help="plans per decision; >1 flies the one most committed to the side")
    sm.add_argument("--color", default="blue")
    sm.add_argument("--layout", nargs="+", choices=LAYOUTS, default=list(LAYOUTS))
    sm.add_argument("--episodes", type=int, default=3)
    sm.add_argument("--seed", type=int, default=0)
    sm.add_argument("--realism", default="calibrated")
    sm.add_argument("--appearance", default="nominal")
    sm.add_argument("--calibration", type=Path, default=ROOT / "sim_calibration")
    sm.add_argument("--seconds", type=float, default=25)
    sm.add_argument("--land-after-m", type=float, default=3.05)
    sm.add_argument("--video", action="store_true")
    sm.add_argument("--video-dir", type=Path)
    sm.add_argument("--results", type=Path)
    args = p.parse_args(argv)
    if args.mode == "sim" and (problem := pole_policy_problem(args.model, args.rules, args.cbf)):
        p.error(problem)
    {"train": train, "eval": evaluate, "sim": sim}[args.mode](args)


if __name__ == "__main__":
    main()
