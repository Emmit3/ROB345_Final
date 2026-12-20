"""Motion model of the real Crazyflie under velocity commands, per axis (forward, sideways):

    the command acts after a delay D, then   v'' = wn^2 (g u(t - D) - v) - 2 zeta wn v'
    plus a slowly varying wobble (AR(1), correlation time wobble_tau_s) that moves the drone.

The second-order response reproduces the real overshoot (about 114% of a sideways step, half-way
at 0.30 s) that the old first-order sim lacked. Each episode can draw its parameters from the
ranges in params.json (domain randomization grounded in the spread of the real flights).
"""
import json
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SUBSTEP = 0.005
AXES = ("forward", "lateral")


def load_params(path=HERE / "params.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def draw_axes(params, rng=None):
    """Per-axis parameters: nominal values, or a uniform draw from each range when rng is given."""
    out = {}
    for name in AXES:
        a = params[name]
        out[name] = {k: (float(rng.uniform(*a["range"][k])) if rng is not None else float(a[k]))
                     for k in ("gain", "wn", "zeta", "delay_s", "wobble_std")}
    return out


class MotionModel:
    """Planar drone state (position, velocity, velocity rate) driven by timed velocity commands."""

    def __init__(self, params, axes, rng, wobble=True, heading=False):
        """heading=True: the drone's heading drifts (takeoff offset + linear drift + wander, fitted on
        real logs); commands and velocities are body frame, positions world frame."""
        self.params, self.rng, self.wobble_on = params, rng, wobble
        self.heading_on = bool(heading) and "heading" in params
        if self.heading_on:
            h = params["heading"]
            self.yaw0 = rng.normal(0, h["yaw0_std_deg"])
            self.yaw_rate = rng.normal(0, h["rate_std_deg_s"][1] if rng.random() < h["rate_mix_p"] else h["rate_std_deg_s"][0])
            self.wander_std = h["wander_std_deg_median"] * np.exp(rng.normal(0, h["wander_std_log_sigma"]))
            self.wander_phi = np.exp(-SUBSTEP / h["wander_tau_s"])
        self.g = np.array([axes[n]["gain"] for n in AXES])
        self.wn = np.array([axes[n]["wn"] for n in AXES])
        self.zeta = np.array([axes[n]["zeta"] for n in AXES])
        self.delay = np.array([axes[n]["delay_s"] for n in AXES])
        self.wobble_std = np.array([axes[n]["wobble_std"] for n in AXES])
        self.phi = np.exp(-SUBSTEP / params["wobble_tau_s"])
        self.reset()

    def reset(self, pos=(0.0, 0.0)):
        self.t = 0.0
        self.pos = np.array(pos, float)
        self.v = np.zeros(2)            # velocity the controller produces
        self.a = np.zeros(2)            # its rate of change
        self.d = np.zeros(2)            # wobble added on top
        self.wander = 0.0               # heading wander (deg)
        self.yaw_deg = float(self.yaw0) if getattr(self, "heading_on", False) else 0.0
        self.cmds = deque([(-1e9, np.zeros(2))])   # (time sent, command), oldest first

    def command(self, t_sent, u):
        self.cmds.append((float(t_sent), np.asarray(u, float)[:2].copy()))

    def acting(self, t):
        """Per axis, the newest command that has passed its delay by time t (read only: the expert
        also asks about future times)."""
        out = np.zeros(2)
        for ax in range(2):
            for ts, u in reversed(self.cmds):
                if ts + self.delay[ax] <= t:
                    out[ax] = u[ax]
                    break
        return out

    def _prune(self):
        """Drop commands that a newer command has replaced on both axes by the current time."""
        while len(self.cmds) > 1 and self.cmds[1][0] + self.delay.max() <= self.t:
            self.cmds.popleft()

    @property
    def velocity(self):
        """Body-frame velocity (forward, left)."""
        return self.v + self.d

    def to_world(self, vec):
        """Rotate body-frame (forward, left) vectors into the world frame at the current heading."""
        c, s = np.cos(np.radians(self.yaw_deg)), np.sin(np.radians(self.yaw_deg))
        vec = np.asarray(vec, float)
        return np.stack([c * vec[..., 0] - s * vec[..., 1], s * vec[..., 0] + c * vec[..., 1]], -1)

    def advance(self, t_end):
        """Integrate to t_end; yields the position after every substep (for collision checks)."""
        while self.t < t_end - 1e-9:
            h = min(SUBSTEP, t_end - self.t)
            self._prune()
            u = self.acting(self.t)
            acc = self.wn ** 2 * (self.g * u - self.v) - 2 * self.zeta * self.wn * self.a
            self.a = self.a + h * acc
            self.v = self.v + h * self.a
            if self.wobble_on:
                phi = self.phi if h == SUBSTEP else np.exp(-h / self.params["wobble_tau_s"])
                self.d = phi * self.d + np.sqrt(1 - phi ** 2) * self.rng.normal(0, self.wobble_std)
            if self.heading_on:
                hp = self.params["heading"]
                self.wander = self.wander_phi * self.wander + np.sqrt(1 - self.wander_phi ** 2) * self.rng.normal(0, self.wander_std)
                self.yaw_deg = float(np.clip(self.yaw0 + self.yaw_rate * self.t + self.wander, -hp["max_abs_deg"], hp["max_abs_deg"]))
                self.pos = self.pos + h * self.to_world(self.v + self.d)
            else:
                self.pos = self.pos + h * (self.v + self.d)
            self.t += h
            yield self.pos

    def tilt_deg(self):
        """Camera (nose_down, left_down) degrees from the current acceleration, as fitted on real logs."""
        k = self.params["tilt"]
        return k["nose_down_deg_per_mps2"] * self.a[0], k["left_down_deg_per_mps2"] * self.a[1]
