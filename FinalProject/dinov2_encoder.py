"""Frozen DINOv2-S/14 patch features for camera-conditioned flight policies."""

import torch
from torch import nn


MODEL_ID = "facebook/dinov2-small"
MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
IMAGE_SIZE = (140, 252)  # 10 rows by 18 columns of 14-pixel patches


class DinoV2Encoder(nn.Module):
    def __init__(self, feature_dim, revision):
        super().__init__()
        try:
            from transformers import Dinov2Model
        except ImportError as exc:
            raise ImportError("DINOv2 requires transformers>=4.45,<5 and safetensors") from exc

        self.backbone = Dinov2Model.from_pretrained(MODEL_ID, revision=revision, use_safetensors=True)
        self.backbone.requires_grad_(False).eval()
        width = self.backbone.config.hidden_size
        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(), nn.Linear(width * 2 * 4, feature_dim), nn.SiLU(),
        )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        # The loader and live player already perform the same crop and ImageNet normalization.
        height, width = images.shape[-2:]
        patch = self.backbone.config.patch_size
        if height < patch or width < patch or height % patch or width % patch:
            raise ValueError(f"DINOv2 image height and width must be positive multiples of {patch}")
        with torch.no_grad():
            tokens = self.backbone(pixel_values=images).last_hidden_state[:, 1:, :]  # discard CLS
            grid = tokens.transpose(1, 2).reshape(len(images), -1, height // patch, width // patch)
        return self.projection(grid)
