"""Batched planar pole course in PyTorch: thousands of drones stepped at once on one GPU.

Plumbing only. It holds the drone's position and velocity, the pole layouts, the
command delay and lag, collisions and the ray caster. What the policy sees, what it
is rewarded for and when an episode ends live in core.py, which you write.

Frame: the room of simulation_room.xml. x forward from the start, y left, meters.
Height is fixed at the 0.5 m hover and yaw at zero, like the course policy (vz = yaw rate = 0).

Every tensor has the batch first: B worlds in parallel.
    pos  (B, 2)  drone center [x, y]
    vel  (B, 2)  drone velocity [vx, vy]
    poles (B, P, 2) pole centers; unused slots have pole_mask False
"""

import math
from dataclasses import dataclass, field

import torch


# Fixed geometry, copied from simulation_room.xml and simulation.py.
DRONE_RADIUS = 0.08          # airframe cylinder
POLE_RADIUS = 0.06           # course poles
WALL_Y = 1.05 - 0.025        # inner face of the side walls
END_WALL_X = 3.7 - 0.025     # inner face of the end wall
CAMERA_OFFSET_X = 0.055      # fpv camera ahead of the drone center
CONTROL_PERIOD = 0.05        # 20 Hz, as on the real drone
# Horizontal field of view of a 640x480 image whose vertical fov is 80 degrees.
CAMERA_HFOV = 2 * math.atan(math.tan(math.radians(40)) * 640 / 480)

# The four layouts of simulation.py, kept for evaluation that matches the course tests.
EVAL_LAYOUTS = {
    "open": (),
    "center": ((1.15, 0.0),),
    "slalom": ((0.85, .10), (1.55, -.12), (2.15, .10)),
    "mirrored": ((0.85, -.10), (1.55, .12), (2.15, -.10)),
}


@dataclass
class Dynamics:
    """How a velocity command becomes motion. One range per parameter; each world draws
    its own value at reset (domain randomization). A range (a, a) means no randomization.

    PLACEHOLDERS. These defaults reproduce the MuJoCo course (velocity actuator kv=0.32 on
    a 0.04 kg body, so tau = 0.04 / 0.32 = 0.125 s, and no delay). They are NOT measured on
    the real Crazyflie. Fitting them from the 68 logged flights is your system-ID step.
    """
    tau_s: tuple = (0.125, 0.125)        # first-order lag time constant of the velocity response
    delay_s: tuple = (0.0, 0.0)          # dead time between sending a command and it acting
    gain: tuple = (1.0, 1.0)             # steady-state velocity / commanded velocity
    vel_noise_std: float = 0.0           # m/s of white noise added to velocity each substep
    substeps: int = 10                   # integration steps per 20 Hz control tick


@dataclass
class Layouts:
    """Random pole layouts drawn at reset. Ranges are guesses about the real course
    (poles between the start and the goal, inside the side lines); check them against
    the room before trusting them."""
    n_poles: tuple = (0, 4)              # inclusive range of pole count
    x_range: tuple = (0.6, 2.3)
    y_range: tuple = (-0.6, 0.6)
    min_gap: float = 0.45                # minimum center distance between poles
    pole_radius: tuple = (POLE_RADIUS, POLE_RADIUS)
    start_y: tuple = (0.0, 0.0)          # drone start, lateral; x starts at 0
    goal_x: float = 2.5                  # center of the 0.5 m goal square
    goal_half_width: float = 0.25


@dataclass
class SimConfig:
    num_worlds: int = 4096
    device: str = "cuda"
    max_poles: int = 4
    dynamics: Dynamics = field(default_factory=Dynamics)
    layouts: Layouts = field(default_factory=Layouts)
    max_speed: float = 0.4               # commands are clipped to this norm, m/s


def _uniform(lo_hi, shape, generator, device):
    lo, hi = lo_hi
    return lo + (hi - lo) * torch.rand(shape, generator=generator, device=device)


class PoleCourse:
    """B worlds of the planar pole course. step() is differentiable with respect to the
    command (no in-place ops on tensors that carry gradient), which a world-model check
    or a direct-gradient baseline can use. Collisions and resets are not differentiable."""

    def __init__(self, cfg: SimConfig, seed: int = 0):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        B, P = cfg.num_worlds, cfg.max_poles
        d = self.device
        self.pos = torch.zeros(B, 2, device=d)
        self.vel = torch.zeros(B, 2, device=d)
        self.poles = torch.zeros(B, P, 2, device=d)
        self.pole_r = torch.full((B, P), POLE_RADIUS, device=d)
        self.pole_mask = torch.zeros(B, P, dtype=torch.bool, device=d)
        self.tau = torch.ones(B, device=d)
        self.delay = torch.zeros(B, device=d)
        self.gain = torch.ones(B, device=d)
        self.t = torch.zeros(B, device=d)                # seconds since reset
        self.start = torch.zeros(B, 2, device=d)
        self.prev_cmd = torch.zeros(B, 2, device=d)
        # Commands of past ticks, newest last, enough to cover the largest delay.
        self.hist_len = int(math.ceil(max(cfg.dynamics.delay_s) / CONTROL_PERIOD)) + 2
        self.cmd_hist = torch.zeros(B, self.hist_len, 2, device=d)

    # ---------- reset ----------
    def reset(self, ids=None, layout=None):
        """Reset worlds `ids` (all if None). `layout` names one of EVAL_LAYOUTS to use it in
        every reset world instead of a random draw."""
        cfg, d, g = self.cfg, self.device, self.gen
        if ids is None:
            ids = torch.arange(cfg.num_worlds, device=d)
        n = len(ids)
        if n == 0:
            return
        L, dyn = cfg.layouts, cfg.dynamics
        if layout is None:
            poles, mask = self._random_layouts(n)
        else:
            poles = torch.zeros(n, cfg.max_poles, 2, device=d)
            mask = torch.zeros(n, cfg.max_poles, dtype=torch.bool, device=d)
            for i, (x, y) in enumerate(EVAL_LAYOUTS[layout]):
                poles[:, i] = torch.tensor([x, y], device=d)
                mask[:, i] = True
        self.poles[ids], self.pole_mask[ids] = poles, mask
        self.pole_r[ids] = _uniform(L.pole_radius, (n, cfg.max_poles), g, d)
        start = torch.zeros(n, 2, device=d)
        start[:, 1] = _uniform(L.start_y, (n,), g, d)
        self.pos[ids] = start
        self.start[ids] = start
        self.vel[ids] = 0
        self.t[ids] = 0
        self.prev_cmd[ids] = 0
        self.cmd_hist[ids] = 0
        self.tau[ids] = _uniform(dyn.tau_s, (n,), g, d)
        self.delay[ids] = _uniform(dyn.delay_s, (n,), g, d)
        self.gain[ids] = _uniform(dyn.gain, (n,), g, d)

    def _random_layouts(self, n):
        """Rejection-sample pole centers with a minimum gap. Unused slots are masked."""
        cfg, d, g, L = self.cfg, self.device, self.gen, self.cfg.layouts
        P = cfg.max_poles
        count = torch.randint(L.n_poles[0], L.n_poles[1] + 1, (n,), generator=g, device=d)
        poles = torch.zeros(n, P, 2, device=d)
        mask = torch.zeros(n, P, dtype=torch.bool, device=d)
        for k in range(P):
            want = count > k
            cand = torch.stack([_uniform(L.x_range, (n, 32), g, d),
                                _uniform(L.y_range, (n, 32), g, d)], -1)        # (n, 32, 2)
            if k > 0:
                gap = (cand[:, :, None] - poles[:, None, :k]).norm(dim=-1)      # (n, 32, k)
                gap = gap.masked_fill(~mask[:, None, :k], float("inf"))
                ok = (gap >= L.min_gap).all(-1)
            else:
                ok = torch.ones(n, 32, dtype=torch.bool, device=d)
            first = ok.float().argmax(-1)                                       # first valid draw
            found = ok.any(-1) & want
            poles[:, k] = cand[torch.arange(n, device=d), first]
            mask[:, k] = found
        return poles, mask

    # ---------- dynamics ----------
    def step(self, cmd):
        """Advance one 20 Hz tick. cmd (B, 2) = commanded [vx, vy] in m/s.
        Returns a dict of what happened during the tick (collision flags are True if any
        substep touched)."""
        cfg, dyn = self.cfg, self.cfg.dynamics
        speed = cmd.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        cmd = cmd * (cfg.max_speed / speed).clamp(max=1.0)
        hist = torch.cat([self.cmd_hist[:, 1:], cmd[:, None]], 1)                # newest last
        h = CONTROL_PERIOD / dyn.substeps
        alpha = 1 - torch.exp(-h / self.tau)[:, None]                            # exact first-order step
        pos, vel = self.pos, self.vel
        hit_pole = torch.zeros(cfg.num_worlds, dtype=torch.bool, device=self.device)
        hit_wall = torch.zeros_like(hit_pole)
        rows = torch.arange(cfg.num_worlds, device=self.device)
        assert float(self.delay.max()) <= CONTROL_PERIOD * (self.hist_len - 1), \
            "a world's delay is longer than the command history; widen Dynamics.delay_s"
        for j in range(dyn.substeps):
            # Which tick's command is acting now, given this world's delay.
            back = torch.ceil((self.delay - j * h) / CONTROL_PERIOD - 1e-6).long()
            back = back.clamp(0, self.hist_len - 1)                              # 0 = this tick
            acting = hist[rows, self.hist_len - 1 - back] * self.gain[:, None]
            vel = vel + alpha * (acting - vel)
            if dyn.vel_noise_std > 0:
                vel = vel + dyn.vel_noise_std * torch.randn(vel.shape, generator=self.gen, device=self.device)
            pos = pos + h * vel
            hp, hw = self.collisions(pos)
            hit_pole |= hp
            hit_wall |= hw
        self.pos, self.vel = pos, vel
        self.cmd_hist = hist.detach()
        self.prev_cmd = cmd.detach()
        self.t = self.t + CONTROL_PERIOD
        return dict(hit_pole=hit_pole, hit_wall=hit_wall)

    def collisions(self, pos):
        """(hit_pole, hit_wall) for positions pos (B, 2), using the airframe radius."""
        gap = (pos[:, None] - self.poles).norm(dim=-1) - self.pole_r - DRONE_RADIUS
        hit_pole = ((gap < 0) & self.pole_mask).any(-1)
        hit_wall = (pos[:, 1].abs() > WALL_Y - DRONE_RADIUS) | (pos[:, 0] > END_WALL_X - DRONE_RADIUS)
        return hit_pole, hit_wall

    def pole_clearance(self):
        """(B,) distance from the airframe edge to the nearest pole surface; +inf with no poles."""
        gap = (self.pos[:, None] - self.poles).norm(dim=-1) - self.pole_r - DRONE_RADIUS
        return gap.masked_fill(~self.pole_mask, float("inf")).min(-1).values

    def in_goal(self):
        L = self.cfg.layouts
        return ((self.pos[:, 0] - L.goal_x).abs() <= L.goal_half_width) & (self.pos[:, 1].abs() <= L.goal_half_width)

    # ---------- sensing ----------
    def raycast(self, bearings, max_range=4.0, poles_only=False):
        """Ray distances from this sim's current position; see raycast_from."""
        return raycast_from(self.pos, self.poles, self.pole_r, self.pole_mask, bearings, max_range, poles_only)


def raycast_from(pos, poles, pole_r, pole_mask, bearings, max_range=4.0, poles_only=False):
    """Distance along each ray from the camera to the first pole or wall.
    pos (B, 2); poles (B, P, 2); pole_r, pole_mask (B, P).
    bearings (R,) shared or (B, R) per world, radians, 0 = straight ahead, positive = left.
    Returns (B, R), capped at max_range. Differentiable in pos, so it can serve as an
    analytic observation head inside imagined rollouts."""
    device = pos.device
    cam = pos + torch.tensor([CAMERA_OFFSET_X, 0.0], device=device)
    bearings = bearings.to(device)
    if bearings.dim() == 1:
        bearings = bearings[None].expand(pos.shape[0], -1)
    dirs = torch.stack([torch.cos(bearings), torch.sin(bearings)], -1)        # (B, R, 2)
    # Poles: solve |cam + s*dir - c| = r for the smaller positive s.
    rel = poles[:, None] - cam[:, None, None]                                  # (B, 1, P, 2)
    b = (rel * dirs[:, :, None]).sum(-1)                                       # (B, R, P)
    c = (rel ** 2).sum(-1) - pole_r[:, None] ** 2                              # (B, 1, P)
    disc = b ** 2 - c
    s = b - torch.sqrt(disc.clamp_min(1e-9))
    valid = (disc > 0) & (s > 0) & pole_mask[:, None]
    dist = torch.where(valid, s, torch.full_like(s, max_range)).min(-1).values  # (B, R)
    if not poles_only:
        dx, dy = dirs[..., 0], dirs[..., 1]
        big = torch.full_like(dist, max_range)
        to_end = torch.where(dx > 1e-6, (END_WALL_X - cam[:, :1]) / dx.clamp_min(1e-6), big)
        to_left = torch.where(dy > 1e-6, (WALL_Y - cam[:, 1:]) / dy.clamp_min(1e-6), big)
        to_right = torch.where(dy < -1e-6, (-WALL_Y - cam[:, 1:]) / dy.clamp_max(-1e-6), big)
        dist = torch.minimum(dist, torch.minimum(to_end, torch.minimum(to_left, to_right)))
    return dist.clamp(max=max_range)
