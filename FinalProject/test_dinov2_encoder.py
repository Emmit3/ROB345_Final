import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from dataloader import ACTION_KEYS
from dinov2_encoder import IMAGE_SIZE, MODEL_ID, MODEL_REVISION
from flow_matching import flow_loss
from model import FlowActionModel
from policy import FlowMatchingPolicy


@unittest.skipUnless(importlib.util.find_spec("transformers"), "install transformers for DINOv2")
class DinoV2Tests(unittest.TestCase):
    def setUp(self):
        from transformers import Dinov2Config, Dinov2Model

        # Use the real transformer at a small width to exercise training and reload without a download.
        backbone = Dinov2Model(Dinov2Config(image_size=56, patch_size=14, hidden_size=24,
                                           num_attention_heads=3, num_hidden_layers=1, mlp_ratio=2))
        loader = patch.object(Dinov2Model, "from_pretrained", side_effect=lambda *a, **kw: copy.deepcopy(backbone))
        self.load_backbone = loader.start()
        self.addCleanup(loader.stop)
        self.config = dict(horizon=2, feature_dim=12, encoder_type="dinov2", backbone_revision=MODEL_REVISION)
        self.model = FlowActionModel(**self.config)

    def test_patch_grid_keeps_left_and_right_and_drops_cls(self):
        encoder = self.model.encoder
        patches = torch.arange(9 * 24.).reshape(1, 9, 24)
        encoder.projection = nn.Identity()
        with patch.object(encoder.backbone, "forward", return_value=SimpleNamespace(last_hidden_state=patches)):
            grid = encoder(torch.zeros(1, 3, 28, 56))
        self.assertEqual(grid.shape, (1, 24, 2, 4))
        torch.testing.assert_close(grid[0, :, 0, 0], patches[0, 1])
        torch.testing.assert_close(grid[0, :, 0, 3], patches[0, 4])
        torch.testing.assert_close(grid[0, :, 1, 0], patches[0, 5])
        with self.assertRaisesRegex(ValueError, "multiples of 14"):
            encoder(torch.zeros(1, 3, 29, 56))

    def test_trainable_layers_round_trip_through_player(self):
        model = self.model.train()
        self.assertFalse(model.encoder.backbone.training)
        images = torch.rand(2, 3, *IMAGE_SIZE)
        optimizer = torch.optim.AdamW(model.learned_layers().parameters(), lr=.001)
        flow_loss(model, images, torch.rand(2, model.horizon, 2)).backward()
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.encoder.backbone.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.learned_layers().parameters()))
        optimizer.step()
        weights = model.learned_layers().state_dict()
        self.assertEqual(sum(t.numel() for t in weights.values()),
                         sum(p.numel() for p in model.parameters() if p.requires_grad))

        settings = dict(action_scale=.2, action_low=[0, -.2], action_high=[.2, .2], sampling_steps=2)
        stats = dict(crop_top=110, image_size=list(IMAGE_SIZE))
        original = FlowMatchingPolicy(model.eval(), stats, **settings)
        frame = np.full((480, 640, 3), 127, np.uint8)
        expected = original.plan_frame(frame, torch.Generator().manual_seed(41))
        self.load_backbone.assert_called_once_with(MODEL_ID, revision=MODEL_REVISION, use_safetensors=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.pt"
            torch.save(dict(model=weights, model_config=self.config, stats=stats, policy_config=settings,
                            action_keys=ACTION_KEYS, val_trials=[41]), path)
            restored = FlowMatchingPolicy.from_checkpoint(path, "cpu")
        actual = restored.plan_frame(frame, torch.Generator().manual_seed(41))
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.shape, (2, 4))
        self.load_backbone.assert_called_with(MODEL_ID, revision=MODEL_REVISION, use_safetensors=True)


class PoolGridTests(unittest.TestCase):
    def test_cnn_pool_grid_changes_only_the_projection(self):
        import torch
        from model import FlowActionModel

        coarse = FlowActionModel(feature_dim=8)
        fine = FlowActionModel(feature_dim=8, pool_grid=(4, 8))
        self.assertEqual(coarse.encoder[-2].in_features * 4, fine.encoder[-2].in_features)
        features = fine.encoder(torch.zeros(2, 3, 144, 256))
        self.assertEqual(tuple(features.shape), (2, 8))
