"""Task design: what the policy sees, what it is paid for, when an episode ends.

v0 WRITTEN BY CLAUDE (2026-12-18) so both policies could be trained the same day. Every
number below is a choice, not a fact; each has a one-line reason. Rewrite any of it, and
put your prediction for the change in PREDICTIONS.md first.

All functions are pure tensor functions of the state, so the same code runs on the true
simulator and inside imagined rollouts through the world model (SuperMimic's "analytic
heads"): gradients flow from reward back through position to the policy.

State pieces (batch first):
    pos, vel   (B, 2)      drone position / velocity, world frame
    hist       (B, K, 2)   last K commands sent, newest last (the delay pipeline)
    ctx        dict        per-episode constants: poles (B,P,2), pole_r, pole_mask (B,P),
                           start (B,2), yaw_off (B,), gamma (B,)  [camera + depth-model noise]
"""

import torch

import sim as S

# ---------------- observation ----------------
N_RAYS = 32                    # one ray per 20 px of a 640 px image; enough to resolve a 12 cm pole at 2 m (3.4 deg)
MAX_RANGE = 6.0                # the real room is bigger than the sim's walls; cap so the far field is "far"
BEARINGS = torch.linspace(-S.CAMERA_HFOV / 2, S.CAMERA_HFOV / 2, N_RAYS)
HIST_OBS = 6                   # commands in flight: delay up to 0.28 s = 5.6 ticks
DROPOUT_START = 0.05           # chance per tick that the analog video starts dropping out
DROPOUT_STAY = 0.6             # chance a dropout continues next tick (mean length 2.5 ticks)
RAY_NOISE = 0.10               # multiplicative per-ray noise on depth (log-normal sigma)
OBS_DIM = N_RAYS + 1 + 2 + 2 + 2 * HIST_OBS


def scan_feature(dist, gamma):
    """Scale-free depth: log distance minus its median over rays. A wrong global scale in
    the depth model (we could not confirm metric scale on real frames) cancels out; poles
    remain as dips whose angular width still encodes their distance. gamma bends the
    depth curve to mimic a depth model that is not linear in true distance."""
    logd = gamma[:, None] * torch.log(dist.clamp_min(0.05))
    return (logd - logd.median(dim=1, keepdim=True).values).clamp(-2, 2)


def sample_ctx_noise(n, gen, device):
    """Per-episode perception randomization."""
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=gen, device=device)
    return dict(yaw_off=u(-0.05, 0.05),          # camera mounted up to 3 degrees off straight
                gamma=u(0.8, 1.2))


def observe(pos, vel, hist, ctx, mem, gen):
    """(obs (B, OBS_DIM), new mem). mem holds the last good scan and whether video is out.
    What the real drone has at flight time: the camera (-> depth scan), the Flow-deck
    estimate of x, y, vx, vy, and the commands it sent itself."""
    B = pos.shape[0]
    dev = pos.device
    bearings = BEARINGS.to(dev)[None] + ctx["yaw_off"][:, None]
    dist = S.raycast_from(pos, ctx["poles"], ctx["pole_r"], ctx["pole_mask"], bearings, MAX_RANGE)
    dist = dist * torch.exp(RAY_NOISE * torch.randn(dist.shape, generator=gen, device=dev))
    feat = scan_feature(dist, ctx["gamma"])
    # Video dropout: hold the last good scan, raise a flag (a real detector would set it).
    p = torch.where(mem["out"], torch.full((B,), DROPOUT_STAY, device=dev), torch.full((B,), DROPOUT_START, device=dev))
    out = torch.rand(B, generator=gen, device=dev) < p
    feat = torch.where(out[:, None], mem["scan"], feat)
    rel = pos - ctx["start"]
    obs = torch.cat([
        feat,
        out.float()[:, None],
        torch.stack([rel[:, 0] / 2.5, rel[:, 1] / 0.5], -1),        # forward progress, sideways offset
        vel / 0.3,
        hist[:, -HIST_OBS:].reshape(B, -1) / 0.3,
    ], -1)
    return obs, dict(scan=feat, out=out)


def init_mem(pos, ctx, gen):
    dist = S.raycast_from(pos, ctx["poles"], ctx["pole_r"], ctx["pole_mask"],
                          BEARINGS.to(pos.device)[None] + ctx["yaw_off"][:, None], MAX_RANGE)
    return dict(scan=scan_feature(dist, ctx["gamma"]), out=torch.zeros(pos.shape[0], dtype=torch.bool, device=pos.device))


# ---------------- reward and termination ----------------
GOAL_X = 2.5                   # hand off to the scripted landing here (README's --land-after-m 2.5)
SAFE = 0.15                    # m of edge-to-edge clearance below which pole proximity costs
LANE = 0.6                     # |y| beyond this costs: the real side rails sit near 0.9 m


def clearance(pos, ctx):
    gap = (pos[:, None] - ctx["poles"]).norm(dim=-1) - ctx["pole_r"] - S.DRONE_RADIUS
    return gap.masked_fill(~ctx["pole_mask"], 10.0).min(-1).values


def soft_done(pos_next, ctx):
    """Differentiable termination probabilities (crash, goal) for imagined rollouts."""
    crash = torch.sigmoid(-clearance(pos_next, ctx) / 0.01)
    wall = torch.sigmoid((pos_next[:, 1].abs() - (S.WALL_Y - S.DRONE_RADIUS)) / 0.01)
    crash = 1 - (1 - crash) * (1 - wall)
    goal = torch.sigmoid((pos_next[:, 0] - ctx["start"][:, 0] - GOAL_X) / 0.01)
    return crash, goal


def reward(pos, pos_next, hist_next, ctx):
    """(B,) reward for one 20 Hz tick, a function of state only (differentiable)."""
    dx = pos_next[:, 0] - pos[:, 0]
    y = pos_next[:, 1] - ctx["start"][:, 1]
    progress = 10.0 * dx                                           # 1 point per 10 cm forward
    near = torch.relu(SAFE - clearance(pos_next, ctx)) / SAFE
    proximity = -2.0 * near ** 2                                   # grows smoothly as a pole gets close
    lane = -5.0 * torch.relu(y.abs() - LANE) ** 2
    # Be centred by the handoff: weight rises over the last 0.6 m before the goal line.
    w = torch.sigmoid((pos_next[:, 0] - ctx["start"][:, 0] - (GOAL_X - 0.6)) / 0.1)
    centre = -3.0 * w * (y / 0.25) ** 2 * 0.05
    da = hist_next[:, -1] - hist_next[:, -2]
    smooth = -0.1 * (da / 0.2).pow(2).sum(-1)                      # the pilot's commands were steps; ours needn't be
    crash, goal = soft_done(pos_next, ctx)
    terminal = -10.0 * crash + 5.0 * goal * torch.exp(-(y / 0.15) ** 2)
    return progress + proximity + lane + centre + smooth + terminal


def hard_done(pos_next, ctx, t, events):
    """Simulator terminations: (crash, goal, timeout) bool tensors."""
    crash = events["hit_pole"] | events["hit_wall"]
    goal = (pos_next[:, 0] - ctx["start"][:, 0] >= GOAL_X) & ~crash
    timeout = (t >= 25.0) & ~crash & ~goal
    return crash, goal, timeout
