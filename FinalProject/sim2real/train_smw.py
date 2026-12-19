"""SuperMimic / Virtuoso-style training of the depth-scan policy.

Loop (one iteration):
  1. Collect: run the policy (+ action noise) in the true batched simulator; store
     transitions in a replay buffer.
  2. World model: fit f(vel, command history, xi) -> (dpos, dvel) on k-step autoregressive
     windows of logged transitions (SuperMimic Eq. 1, dynamics term only; reward,
     observation and termination are analytic heads from core.py).
  3. Policy: start imagined rollouts at replay states, roll H steps through the frozen
     world model, sum discounted rewards with a soft survival weight, add gamma^H V(s_H),
     and backpropagate the return into the policy (BPTT).
  4. Critic: fit V to TD(lambda) returns of the same imagined rollouts (Huber loss).

Run (palisades): CUDA_VISIBLE_DEVICES=0 .venv/bin/python sim2real/train_smw.py --out runs/smw-depth
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import sim as S  # noqa: E402

T = S.CONTROL_PERIOD
# Dynamics randomization from the system-ID fit on the 68 real flights (per-flight 5-95%
# ranges plus margin; delay also covers ~20 ms of depth inference on the Mac).
DYN = S.Dynamics(tau_s=(0.07, 0.18), delay_s=(0.12, 0.28), gain=(0.93, 1.07), vel_noise_std=0.003)
XI_LO = torch.tensor([0.07, 0.12, 0.93])
XI_HI = torch.tensor([0.18, 0.28, 1.07])
VX_MAX, VY_MAX = 0.25, 0.25     # stay near the 0.2 m/s commands the dynamics were fitted on


def mlp(i, o, h=256, n=3, act=nn.SiLU):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(C.OBS_DIM, 2, 256, 3)

    def forward(self, obs):
        z = torch.tanh(self.net(obs))
        return torch.stack([VX_MAX / 2 * (1 + z[:, 0]), VY_MAX * z[:, 1]], -1)


class WorldModel(nn.Module):
    """One 20 Hz tick: (vel, command history incl. the new command, xi) -> (dpos, dvel).
    Position does not enter: the dynamics are the same everywhere in the room."""
    def __init__(self, K):
        super().__init__()
        self.net = mlp(2 + 2 * K + 3, 4, 256, 3)

    def forward(self, pos, vel, hist, xi):
        o = self.net(torch.cat([vel / 0.3, hist.flatten(1) / 0.3, xi], -1))
        return pos + 0.02 * o[:, :2], vel + 0.05 * o[:, 2:]


def critic_input(pos, vel, hist, ctx, xi):
    rel = ctx["poles"] - pos[:, None]
    rel = torch.where(ctx["pole_mask"][..., None], rel, torch.zeros_like(rel))
    return torch.cat([(pos - ctx["start"]) / torch.tensor([2.5, 0.5], device=pos.device), vel / 0.3,
                      hist.flatten(1) / 0.3, rel.flatten(1), (ctx["pole_r"] * ctx["pole_mask"]).flatten(1) * 10,
                      ctx["pole_mask"].float().flatten(1), xi], -1)


def xi_of(course):
    lo, hi = XI_LO.to(course.device), XI_HI.to(course.device)
    raw = torch.stack([course.tau, course.delay, course.gain], -1)
    return 2 * (raw - lo) / (hi - lo) - 1


class Env:
    """True simulator + per-episode perception noise + observation memory."""
    def __init__(self, n, device, seed, layout=None):
        cfg = S.SimConfig(num_worlds=n, device=device, dynamics=copy.deepcopy(DYN))
        self.sim = S.PoleCourse(cfg, seed=seed)
        self.layout = layout
        self.gen = self.sim.gen
        self.noise = C.sample_ctx_noise(n, self.gen, self.sim.device)
        self.reset(torch.arange(n, device=self.sim.device))

    def ctx(self):
        s = self.sim
        return dict(poles=s.poles, pole_r=s.pole_r, pole_mask=s.pole_mask, start=s.start, **self.noise)

    def reset(self, ids):
        if len(ids) == 0:
            return
        self.sim.reset(ids, layout=self.layout)
        fresh = C.sample_ctx_noise(len(ids), self.gen, self.sim.device)
        for k in self.noise:
            self.noise[k][ids] = fresh[k]
        mem = C.init_mem(self.sim.pos, self.ctx(), self.gen)
        if not hasattr(self, "mem"):
            self.mem = mem
        else:
            self.mem["scan"][ids] = mem["scan"][ids]
            self.mem["out"][ids] = False

    def observe(self):
        obs, self.mem = C.observe(self.sim.pos, self.sim.vel, self.sim.cmd_hist, self.ctx(), self.mem, self.gen)
        return obs


class Replay:
    def __init__(self, W, L, K, P, device):
        z = lambda *s: torch.zeros(W, L, *s, device=device)
        self.pos, self.vel, self.hist = z(2), z(2), z(K, 2)          # state before the step (hist excludes the new command)
        self.act, self.npos, self.nvel = z(2), z(2), z(2)
        self.done = torch.zeros(W, L, dtype=torch.bool, device=device)
        self.ctx = dict(poles=z(P, 2), pole_r=z(P), pole_mask=torch.zeros(W, L, P, dtype=torch.bool, device=device),
                        start=z(2), yaw_off=z(), gamma=z())
        self.xi = z(3)
        self.W, self.L, self.ptr, self.size = W, L, 0, 0

    def add(self, pos, vel, hist, act, npos, nvel, done, ctx, xi):
        i = self.ptr
        self.pos[:, i], self.vel[:, i], self.hist[:, i] = pos, vel, hist
        self.act[:, i], self.npos[:, i], self.nvel[:, i], self.done[:, i] = act, npos, nvel, done
        for k in self.ctx:
            self.ctx[k][:, i] = ctx[k]
        self.xi[:, i] = xi
        self.ptr = (self.ptr + 1) % self.L
        self.size = min(self.size + 1, self.L)

    def _index(self, n, k, gen):
        """Random (world, start) whose k transitions are consecutive and do not cross a reset."""
        dev = self.pos.device
        for _ in range(20):
            w = torch.randint(self.W, (n * 2,), generator=gen, device=dev)
            # oldest valid start is ptr - size (ring), newest is ptr - k
            off = torch.randint(self.size - k + 1, (n * 2,), generator=gen, device=dev)
            start = (self.ptr - self.size + off) % self.L
            steps = (start[:, None] + torch.arange(k, device=dev)) % self.L
            ok = ~self.done[w[:, None], steps][:, :-1].any(-1)
            if ok.sum() >= n:
                idx = ok.nonzero().flatten()[:n]
                return w[idx], steps[idx]
        raise RuntimeError("not enough clean windows")

    def windows(self, n, k, gen):
        w, steps = self._index(n, k, gen)
        g = lambda x: x[w[:, None], steps]
        return dict(pos=g(self.pos), vel=g(self.vel), hist=g(self.hist), act=g(self.act),
                    npos=g(self.npos), nvel=g(self.nvel), xi=g(self.xi)[:, 0])

    def starts(self, n, gen):
        w, steps = self._index(n, 1, gen)
        s = steps[:, 0]
        ctx = {k: v[w, s] for k, v in self.ctx.items()}
        return self.pos[w, s], self.vel[w, s], self.hist[w, s], ctx, self.xi[w, s]


def shift(hist, a):
    return torch.cat([hist[:, 1:], a[:, None]], 1)


def wm_loss(wm, b, k):
    pos, vel, hist = b["pos"][:, 0], b["vel"][:, 0], b["hist"][:, 0]
    origin = pos
    loss = 0.0
    for j in range(k):
        hist = shift(hist, b["act"][:, j])
        pos, vel = wm(pos, vel, hist, b["xi"])
        loss = loss + (((pos - origin) - (b["npos"][:, j] - origin)) / 0.003).pow(2).sum(-1).mean() \
                    + ((vel - b["nvel"][:, j]) / 0.01).pow(2).sum(-1).mean()
    return loss / k


def imagine(policy, wm, critic_t, starts, H, gamma, gen):
    """H-step imagined rollout. Returns policy objective (differentiable) and detached
    pieces for the critic."""
    pos, vel, hist, ctx, xi = starts
    mem = C.init_mem(pos, ctx, gen)
    alive = torch.ones(pos.shape[0], device=pos.device)
    J = 0.0
    states, rewards, conts = [], [], []
    for t in range(H):
        states.append(critic_input(pos, vel, hist, ctx, xi))
        obs, mem = C.observe(pos, vel, hist, ctx, mem, gen)
        a = policy(obs)
        hist_n = shift(hist, a)
        pos_n, vel_n = wm(pos, vel, hist_n, xi)
        r = C.reward(pos, pos_n, hist_n, ctx)
        crash, goal = C.soft_done(pos_n, ctx)
        J = J + (gamma ** t) * alive * r
        cont = (1 - crash) * (1 - goal)
        rewards.append(r)
        conts.append(cont)
        alive = alive * cont
        pos, vel, hist = pos_n, vel_n, hist_n
    sH = critic_input(pos, vel, hist, ctx, xi)
    states.append(sH)
    J = J + (gamma ** H) * alive * critic_t(sH).squeeze(-1)
    return J.mean(), [s.detach() for s in states], [r.detach() for r in rewards], [c.detach() for c in conts]


def td_lambda(critic_t, states, rewards, conts, gamma, lam):
    with torch.no_grad():
        v = [critic_t(s).squeeze(-1) for s in states]
        G = v[-1]
        targets = []
        for t in reversed(range(len(rewards))):
            G = rewards[t] + gamma * conts[t] * ((1 - lam) * v[t + 1] + lam * G)
            targets.append(G)
        return targets[::-1]


@torch.no_grad()
def evaluate(policy, device, seed, layouts, n_random=2048, n_fixed=256):
    out = {}
    for layout in layouts:
        n = n_random if layout == "random" else n_fixed
        env = Env(n, device, seed, None if layout == "random" else layout)
        result = torch.zeros(n, dtype=torch.long, device=device)      # 0 running, 1 success, 2 outside goal, 3 crash, 4 timeout
        y_at = torch.zeros(n, device=device)
        t_at = torch.zeros(n, device=device)
        for _ in range(int(25 / T) + 1):
            running = result == 0
            if not running.any():
                break
            a = policy(env.observe())
            ev = env.sim.step(a)
            crash, goal, timeout = C.hard_done(env.sim.pos, env.ctx(), env.sim.t, ev)
            y = env.sim.pos[:, 1] - env.sim.start[:, 1]
            inside = y.abs() <= 0.25
            new = torch.where(crash, 3, torch.where(goal & inside, 1, torch.where(goal, 2, torch.where(timeout, 4, 0))))
            set_now = running & (new > 0)
            result[set_now] = new[set_now]
            y_at[set_now & goal] = y[set_now & goal]
            t_at[set_now & goal] = env.sim.t[set_now & goal]
        result[result == 0] = 4
        reached = (result == 1) | (result == 2)
        out[layout] = dict(n=n, success=float((result == 1).float().mean()), outside_goal=float((result == 2).float().mean()),
                           crash=float((result == 3).float().mean()), timeout=float((result == 4).float().mean()),
                           mean_abs_y_at_goal=float(y_at[reached].abs().mean()) if reached.any() else None,
                           mean_time_s=float(t_at[reached].mean()) if reached.any() else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--worlds", type=int, default=4096)
    ap.add_argument("--warmup", type=int, default=200, help="world-model-only iterations")
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--safe", type=float, default=C.SAFE, help="clearance (m) below which pole proximity costs")
    args = ap.parse_args()
    C.SAFE = args.safe
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({**vars(args), "out": str(args.out), "dyn": DYN.__dict__}, indent=2, default=str))

    env = Env(args.worlds, dev, args.seed)
    K = env.sim.hist_len
    P = env.sim.cfg.max_poles
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    policy, wm = Policy().to(dev), WorldModel(K).to(dev)
    crit_in = critic_input(env.sim.pos, env.sim.vel, env.sim.cmd_hist, env.ctx(), xi_of(env.sim)).shape[1]
    critic = mlp(crit_in, 1, 256, 3).to(dev)
    critic_t = copy.deepcopy(critic).requires_grad_(False)
    opt_p = torch.optim.Adam(policy.parameters(), lr=3e-4)
    opt_w = torch.optim.Adam(wm.parameters(), lr=1e-3)
    opt_c = torch.optim.Adam(critic.parameters(), lr=5e-4)
    buf = Replay(args.worlds, 1000, K, P, dev)
    log = open(args.out / "metrics.jsonl", "w")
    t0 = time.time()
    for it in range(args.iters + 1):
        # 1. collect 16 ticks
        policy.eval()
        noise_std = 0.10 if it < args.warmup else 0.05
        with torch.no_grad():
            for _ in range(16):
                s = env.sim
                pos, vel, hist, ctx, xi = s.pos.clone(), s.vel.clone(), s.cmd_hist.clone(), {k: v.clone() for k, v in env.ctx().items()}, xi_of(s)
                a = policy(env.observe())
                a = a + noise_std * torch.randn(a.shape, generator=gen, device=dev)
                a = torch.stack([a[:, 0].clamp(-0.05, VX_MAX + 0.05), a[:, 1].clamp(-VY_MAX - 0.05, VY_MAX + 0.05)], -1)
                ev = s.step(a)
                crash, goal, timeout = C.hard_done(s.pos, env.ctx(), s.t, ev)
                done = crash | goal | timeout
                buf.add(pos, vel, hist, a, s.pos, s.vel, done, ctx, xi)
                env.reset(done.nonzero().flatten())
        policy.train()
        rec = dict(iter=it)
        # 2. world model
        if buf.size >= args.k + 1:
            for _ in range(4):
                lw = wm_loss(wm, buf.windows(1536, args.k, gen), args.k)
                opt_w.zero_grad()
                lw.backward()
                nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
                opt_w.step()
            rec["wm_loss"] = float(lw)
        # 3-4. policy and critic through the frozen world model
        if it >= args.warmup:
            wm.requires_grad_(False)
            J, states, rewards, conts = imagine(policy, wm, critic_t, buf.starts(2048, gen), args.H, args.gamma, gen)
            loss_p = -J / args.H
            opt_p.zero_grad()
            loss_p.backward()
            gn = nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt_p.step()
            wm.requires_grad_(True)
            targets = td_lambda(critic_t, states, rewards, conts, args.gamma, args.lam)
            S_all = torch.cat(states[:-1])
            G_all = torch.cat(targets)
            for _ in range(4):
                idx = torch.randint(len(S_all), (8192,), generator=gen, device=dev)
                lc = F.huber_loss(critic(S_all[idx]).squeeze(-1), G_all[idx])
                opt_c.zero_grad()
                lc.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                opt_c.step()
            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_t.parameters()):
                    pt.lerp_(p, 0.005)
            rec.update(J=float(J), policy_grad_norm=float(gn), critic_loss=float(lc),
                       imagined_reward_per_step=float(torch.stack(rewards).mean()))
        if it % args.eval_every == 0 and it >= args.warmup:
            policy.eval()
            rec["eval"] = evaluate(policy, dev, 1000 + it, ["random"] + list(S.EVAL_LAYOUTS))
            torch.save(dict(policy=policy.state_dict(), wm=wm.state_dict(), critic=critic.state_dict(), iter=it,
                            obs_dim=C.OBS_DIM, K=K), args.out / f"ckpt_{it:05d}.pt")
            policy.train()
        if it % 25 == 0 or "eval" in rec:
            rec["elapsed_s"] = round(time.time() - t0, 1)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            short = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "eval"}
            print(short, flush=True)
            if "eval" in rec:
                for lay, e in rec["eval"].items():
                    print(f"   {lay:9s} success {e['success']:.3f}  outside {e['outside_goal']:.3f}  crash {e['crash']:.3f}  "
                          f"timeout {e['timeout']:.3f}  |y|@goal {e['mean_abs_y_at_goal']}  t {e['mean_time_s']}", flush=True)


if __name__ == "__main__":
    main()
