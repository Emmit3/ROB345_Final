"""Image-conditioned vector field over a sequence of planar flight commands."""

import torch
from torch import nn

from dinov2_encoder import MODEL_REVISION, DinoV2Encoder


class FlowActionModel(nn.Module):
    def __init__(self, horizon=1, feature_dim=64, encoder_type="cnn", backbone_revision=MODEL_REVISION,
                 pool_grid=(2, 4)):
        super().__init__()
        if horizon < 1:
            raise ValueError("horizon must be at least one")
        self.horizon = horizon
        if encoder_type == "cnn":
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=4, padding=2), nn.SiLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
                # Retain horizontal position so the head can distinguish left from right.
                nn.AdaptiveAvgPool2d(tuple(pool_grid)), nn.Flatten(),
                nn.Linear(48 * pool_grid[0] * pool_grid[1], feature_dim), nn.SiLU(),
            )
        elif encoder_type == "dinov2":
            self.encoder = DinoV2Encoder(feature_dim, backbone_revision, pool_grid)
        else:
            raise ValueError(f"Unknown image encoder: {encoder_type}")
        self.head = nn.Sequential(
            nn.Linear(feature_dim + 2 * horizon + 1, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 2 * horizon),
        )

    def learned_layers(self):
        """Checkpoint the trained weights. Frozen DINOv2 weights come from the saved revision."""
        encoder = self.encoder.projection if isinstance(self.encoder, DinoV2Encoder) else self.encoder
        return nn.ModuleDict({"encoder": encoder, "head": self.head})

    def velocity(self, features, action, time):
        """Return d(action)/d(time), shaped [batch, horizon, 2]."""
        inputs = torch.cat((features, action.flatten(1), time), dim=1)
        return self.head(inputs).reshape_as(action)

    def forward(self, image, action, time):
        return self.velocity(self.encoder(image), action, time)
