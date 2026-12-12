"""Load a flow policy and produce physical Crazyflie commands from camera images."""

import time

import numpy as np
import torch

from dataloader import ACTION_KEYS, preprocess_frame
from flow_matching import sample_actions
from model import FlowActionModel


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class FlowMatchingPolicy:
    def __init__(self, model, stats, *, action_scale, action_low, action_high, sampling_steps,
                 val_trials=(), test_trials=(), seed=0):
        self.model = model
        self.stats = stats
        self.device = next(model.parameters()).device
        self.action_scale = action_scale
        self.low = torch.tensor(action_low, dtype=torch.float32, device=self.device)
        self.high = torch.tensor(action_high, dtype=torch.float32, device=self.device)
        self.sampling_steps = sampling_steps
        self.val_trials = tuple(val_trials)
        self.test_trials = tuple(test_trials)
        self.seed = seed

    @classmethod
    def from_checkpoint(cls, path, device=None):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["action_keys"] != ACTION_KEYS:
            raise ValueError(f"Unexpected checkpoint command order: {saved['action_keys']}")
        model = FlowActionModel(**saved["model_config"])
        model.learned_layers().load_state_dict(saved["model"])
        model.to(device or default_device()).eval()
        return cls(model, saved["stats"], val_trials=saved["val_trials"], test_trials=saved.get("test_trials", ()),
                   seed=saved.get("seed", 0),
                   **saved["policy_config"])

    @torch.inference_mode()
    def plan_observations(self, images, generator=None, noise=None):
        """Processed images [B, 3, H, W] -> commands [B, horizon, 4] in m/s and deg/s."""
        actions = sample_actions(self.model, images.to(self.device), self.sampling_steps, generator, noise)
        if not torch.isfinite(actions).all():
            raise ValueError("Policy produced a non-finite action")
        planar = torch.clamp(actions * self.action_scale, self.low, self.high)
        return torch.cat((planar, torch.zeros_like(planar)), dim=-1)

    def plan_frame(self, frame_bgr, generator=None, noise=None):
        """Raw receiver frame -> NumPy array [horizon, 4], ordered vx, vy, vz, yaw_rate."""
        if frame_bgr is None or frame_bgr.shape != (480, 640, 3) or frame_bgr.dtype != np.uint8:
            raise ValueError("Expected a raw 640x480 uint8 BGR receiver frame")
        image = preprocess_frame(frame_bgr, self.stats["crop_top"], tuple(self.stats["image_size"]))
        return self.plan_observations(image, generator, noise)[0].cpu().numpy()


class SteadyPolicy:
    """Closed-loop wrapper: one noise draw per flight and an exponential filter on the commands.

    A fresh noise draw on every frame makes the same view give a slightly different command 20 times
    a second; the drone then keeps accelerating and the camera tilts with it. With fixed noise the same
    view gives the same command, and the filter keeps `smoothing` of the previous command each frame
    (0.7 at 20 Hz is a time constant of about 0.14 s).
    """

    """
    With `execute` set (models that predict a plan, horizon > 1) the wrapper instead commits to each
    plan: it returns the step of the current plan that matches the time since it was made, and only
    runs the model again once `execute` steps have been used (receding horizon, as in Diffusion Policy).
    `skip` drops the first plan steps to cover the delay between the camera frame and the command.
    No output smoothing is applied in this mode: averaging two plans can blend a left and a right dodge.
    """

    def __init__(self, policy, smoothing=0.7, noise="fixed", execute=None, skip=0, rate=20.0,
                 clock=time.perf_counter):
        if not 0 <= smoothing < 1:
            raise ValueError("smoothing must be in [0, 1)")
        if noise not in ("fixed", "fresh"):
            raise ValueError("noise must be 'fixed' or 'fresh'")
        horizon = policy.model.horizon
        if execute is not None and not (1 <= execute and 0 <= skip and skip + execute <= horizon):
            raise ValueError(f"need 1 <= execute and skip + execute <= horizon ({horizon})")
        self.policy, self.smoothing, self.noise_mode = policy, smoothing, noise
        self.execute, self.skip, self.rate, self.clock = execute, skip, rate, clock
        self.generator = self.noise = self.previous = None     # drawn by reset(), or on the first frame
        self.plan = self.plan_time = None

    def set_clock(self, clock):
        """Use another time source, e.g. simulated time."""
        self.clock = clock

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def reset(self, seed=0):
        """Start a new flight: forget the previous command and draw this flight's noise."""
        self.generator = torch.Generator().manual_seed(seed)
        self.noise = None
        if self.noise_mode == "fixed":
            self.noise = torch.randn((1, self.policy.model.horizon, 2), generator=self.generator)
        self.previous = self.plan = self.plan_time = None

    def _plan_step(self, now):
        return self.skip + int((now - self.plan_time) * self.rate + 1e-6)

    def plan_frame(self, frame_bgr, generator=None):
        if self.generator is None:
            self.reset(self.policy.seed)
        if self.execute is not None:
            now = self.clock()
            if self.plan is None or self._plan_step(now) >= self.skip + self.execute:
                self.plan = self.policy.plan_frame(frame_bgr, generator or self.generator, self.noise)
                self.plan_time = now
            return self.plan[min(self._plan_step(now), len(self.plan) - 1):]
        plan = self.policy.plan_frame(frame_bgr, generator or self.generator, self.noise)
        if self.previous is not None:
            plan = self.smoothing * self.previous + (1 - self.smoothing) * plan
        self.previous = plan
        return plan


def replay_actions(policy, loader, seed=0):
    """Replay in loader order. Score the first action that the player would execute."""
    generator = torch.Generator().manual_seed(seed)
    predicted, reference = [], []
    for batch in loader:
        plans = policy.plan_observations(batch["observation"], generator)
        predicted.append(plans[:, 0].cpu())
        reference.append(batch["action"])
    if not predicted:
        empty = torch.empty((0, len(ACTION_KEYS)))
        return empty, empty.clone()
    return torch.cat(predicted), torch.cat(reference)


def action_errors(predicted, reference):
    error = (predicted[:, :2] - reference[:, :2]).abs()
    turning = reference[:, 1] != 0
    return {
        "frames": len(reference),
        "mae": error.mean().item() if len(error) else None,
        "vx_mae": error[:, 0].mean().item() if len(error) else None,
        "vy_mae": error[:, 1].mean().item() if len(error) else None,
        "turn_frames": turning.sum().item(),
        "turn_vy_mae": error[turning, 1].mean().item() if turning.any() else None,
    }
