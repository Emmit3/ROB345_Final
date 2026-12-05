"""Straight-line conditional flow matching. Actions here are in model units."""

import torch
import torch.nn.functional as F


def flow_loss(model, images, expert):
    """Train on a normalized expert action sequence [batch, horizon, 2]."""
    noise = torch.randn_like(expert)
    time = torch.rand((len(expert), 1), device=expert.device, dtype=expert.dtype)
    mixed = torch.lerp(noise, expert, time.unsqueeze(-1))
    return F.mse_loss(model(images, mixed, time), expert - noise)


@torch.inference_mode()
def sample_actions(model, images, steps, generator=None):
    """Integrate from noise to actions, encoding the image once per plan."""
    if steps < 1:
        raise ValueError("sampling steps must be at least one")
    features = model.encoder(images)
    # A CPU generator gives repeatable validation samples across accelerator types.
    actions = torch.randn((len(images), model.horizon, 2), generator=generator,
                          dtype=features.dtype, device="cpu").to(features.device)
    for step in range(steps):
        time = actions.new_full((len(images), 1), step / steps)
        actions = actions + model.velocity(features, actions, time) / steps
    return actions
