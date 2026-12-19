"""Distill the depth-scan teacher into an RGB student with DAgger in the rendered sim.

Why distill instead of training RGB through the world model: an image observation is not
a differentiable function of the state (no analytic observation head), so the RGB policy
cannot get SuperMimic's BPTT gradient directly. The teacher can (its depth scan is a
differentiable ray cast), so the teacher is trained SuperMimic-style and the student
imitates it on the states the student itself visits (DAgger: Ross et al. 2011).

Both policies get the same non-camera inputs (Flow-deck x, y, vx, vy, commands sent,
video-dropout flag) and the same dynamics randomization. Only the camera input differs:
depth scan for the teacher, rendered RGB with visual randomization for the student.
During a dropout the student is shown its last good image, as the teacher is.

Run (palisades): CUDA_VISIBLE_DEVICES=1 .venv/bin/python sim2real/distill_rgb.py \
    --teacher runs/smw-depth/ckpt_03000.pt --out runs/rgb-student
Rendering goes through EGL device 1, which is GPU 0 on palisades (checked with nvidia-smi).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import render as Rn  # noqa: E402
import sim as S  # noqa: E402
from train_smw import Env, Policy, VX_MAX, VY_MAX, T  # noqa: E402

PROPRIO = C.OBS_DIM - C.N_RAYS - 0        # everything after the scan: flag, x, y, vx, vy, commands


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.SiLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.SiLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.SiLU(),
            nn.Flatten())
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, 3, Rn.IMG_H, Rn.IMG_W)).shape[1]
        self.head = nn.Sequential(nn.Linear(n + PROPRIO, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))

    no_hist = False                            # set True to hide the commands sent (causal-confusion ablation)

    def forward(self, img_u8, proprio):
        if self.no_hist:
            proprio = torch.cat([proprio[:, :5], torch.zeros_like(proprio[:, 5:])], -1)
        x = img_u8.permute(0, 3, 1, 2).float() / 255.0
        z = torch.tanh(self.head(torch.cat([self.cnn((x - 0.45) / 0.25), proprio], -1)))
        return torch.stack([VX_MAX / 2 * (1 + z[:, 0]), VY_MAX * z[:, 1]], -1)


def augment(img_u8, gen):
    """Camera-level randomization on top of the rendered scene: exposure, white balance,
    contrast, sensor noise. Returns uint8."""
    x = img_u8.float() / 255
    B = x.shape[0]
    r = lambda *s: torch.rand(*s, generator=gen, device=x.device)
    x = x * (0.4 + 0.9 * r(B, 1, 1, 1)) * (0.8 + 0.4 * r(B, 1, 1, 3))
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * (0.6 + 0.8 * r(B, 1, 1, 1)) + m
    x = x + 0.06 * r(B, 1, 1, 1) * torch.randn(x.shape, generator=gen, device=x.device)
    return (x.clamp(0, 1) * 255).to(torch.uint8)


class RGBWorlds:
    """Env plus per-episode looks, rendering and image hold during dropouts."""
    def __init__(self, n, device, seed, renderer, layout=None):
        self.env = Env(n, device, seed, layout)
        self.R = renderer
        self.rng = np.random.default_rng(seed)
        self.looks = Rn.sample_looks(n, self.rng)
        self.last = None

    def reset(self, ids):
        self.env.reset(ids)
        if len(ids):
            idx = ids.cpu().numpy()
            fresh = Rn.sample_looks(len(idx), self.rng)
            for k in self.looks:
                self.looks[k][idx] = fresh[k]

    def observe(self):
        """(teacher obs, student image uint8 on device, student proprio)."""
        obs = self.env.observe()
        s, ctx = self.env.sim, self.env.ctx()
        img = self.R(s.pos.cpu().numpy(), s.poles.cpu().numpy(), s.pole_r.cpu().numpy(), s.pole_mask.cpu().numpy(),
                     ctx["yaw_off"].cpu().numpy(), self.looks)
        img = torch.from_numpy(img).to(s.device)
        out = self.env.mem["out"]
        if self.last is not None:
            img = torch.where(out[:, None, None, None], self.last, img)
        self.last = img
        return obs, img, obs[:, C.N_RAYS:]


@torch.no_grad()
def evaluate(student, renderer, device, seed, n=64):
    res = {}
    for layout in ["random"] + list(S.EVAL_LAYOUTS):
        w = RGBWorlds(n, device, seed, renderer, None if layout == "random" else layout)
        result = torch.zeros(n, dtype=torch.long, device=device)
        for _ in range(int(25 / T) + 1):
            if (result > 0).all():
                break
            _, img, prop = w.observe()
            ev = w.env.sim.step(student(img, prop))
            crash, goal, timeout = C.hard_done(w.env.sim.pos, w.env.ctx(), w.env.sim.t, ev)
            y = w.env.sim.pos[:, 1] - w.env.sim.start[:, 1]
            new = torch.where(crash, 3, torch.where(goal & (y.abs() <= 0.25), 1, torch.where(goal, 2, torch.where(timeout, 4, 0))))
            now = (result == 0) & (new > 0)
            result[now] = new[now]
        result[result == 0] = 4
        res[layout] = dict(n=n, success=float((result == 1).float().mean()), outside_goal=float((result == 2).float().mean()),
                           crash=float((result == 3).float().mean()), timeout=float((result == 4).float().mean()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worlds", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--ticks", type=int, default=200)
    ap.add_argument("--steps", type=int, default=3000, help="gradient steps per round")
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-hist", action="store_true", help="student does not see the commands it sent")
    args = ap.parse_args()
    Student.no_hist = args.no_hist
    args.out.mkdir(parents=True, exist_ok=True)
    renderer = Rn.Renderer(args.procs, device_id=1)
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    teacher = Policy().to(dev).eval()
    teacher.load_state_dict(torch.load(args.teacher, map_location=dev)["policy"])
    student = Student().to(dev)
    opt = torch.optim.Adam(student.parameters(), lr=3e-4)
    data_img, data_prop, data_act = [], [], []
    w = RGBWorlds(args.worlds, dev, args.seed, renderer)
    log = open(args.out / "metrics.jsonl", "w")
    t0 = time.time()
    for rnd in range(args.rounds):
        beta = [1.0, 0.5, 0.25][rnd] if rnd < 3 else 0.0     # chance to fly the teacher's action this round
        student.eval()
        with torch.no_grad():
            for _ in range(args.ticks):
                obs, img, prop = w.observe()
                a_t = teacher(obs)
                a_s = student(img, prop)
                use_t = torch.rand(args.worlds, generator=gen, device=dev) < beta
                ev = w.env.sim.step(torch.where(use_t[:, None], a_t, a_s))
                crash, goal, timeout = C.hard_done(w.env.sim.pos, w.env.ctx(), w.env.sim.t, ev)
                data_img.append(img.cpu())
                data_prop.append(prop.cpu())
                data_act.append(a_t.cpu())
                w.reset((crash | goal | timeout).nonzero().flatten())
        I, Pp, A = torch.cat(data_img), torch.cat(data_prop), torch.cat(data_act)
        student.train()
        for step in range(args.steps):
            idx = torch.randint(len(I), (256,))
            img = augment(I[idx].to(dev, non_blocking=True), gen)
            loss = F.mse_loss(student(img, Pp[idx].to(dev)) / 0.1, A[idx].to(dev) / 0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        student.eval()
        ev = evaluate(student, renderer, dev, 5000 + rnd)
        rec = dict(round=rnd, beta=beta, samples=len(I), loss=float(loss), eval=ev, elapsed_s=round(time.time() - t0, 1))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"round {rnd} beta {beta} samples {len(I)} loss {float(loss):.4f} t {rec['elapsed_s']}s", flush=True)
        for lay, e in ev.items():
            print(f"   {lay:9s} success {e['success']:.3f}  outside {e['outside_goal']:.3f}  crash {e['crash']:.3f}  timeout {e['timeout']:.3f}", flush=True)
        torch.save(dict(student=student.state_dict(), round=rnd), args.out / f"student_{rnd}.pt")
    renderer.close()


if __name__ == "__main__":
    main()
