import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from dataloader import CrazyflieILDataset, preprocess_frame


def write_trial(root, number, frames=12, crop=110, seed=0):
    rng = np.random.default_rng(seed)
    trial = root / f"trial_{number:02d}"
    (trial / "images").mkdir(parents=True)
    (trial / "masks").mkdir()
    log = []
    for i in range(frames):
        image = rng.integers(0, 255, (480 - crop, 640, 3), dtype=np.uint8)
        image[:, 280:360] = (200, 60, 40)                     # a blue pole (BGR)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[:, 280:360] = 255
        name = f"frame_{i:06d}"
        cv2.imwrite(str(trial / "images" / f"{name}.jpg"), image)
        cv2.imwrite(str(trial / "masks" / f"{name}.png"), mask)
        action = [.2, (.2 if i % 3 == 0 else -.2 if i % 3 == 1 else 0.), 0., 0.]
        state = dict(x=.05 * i, y=0., z=.5, vx=.2, vy=0., vz=0., roll=0., pitch=0., yaw=0.)
        log.append(dict(timestep=i, timestamp=.05 * i, image_path=f"images/{name}.jpg", state=state, action=action))
    (trial / "data_log.json").write_text(json.dumps(log))
    (trial / "metadata.json").write_text(json.dumps(dict(crop_top=crop, collection_rate_hz=20.0)))
    return trial


@unittest.skipUnless(torch.cuda.is_available(), "the GPU data pipeline needs CUDA")
class GPUDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data = root / "data"
        self.cache = root / "cache"
        write_trial(self.data, 1, seed=1)
        write_trial(self.data, 2, seed=2)
        self.dataset = CrazyflieILDataset(self.data, trial_numbers=[1, 2], image_size=(140, 252),
                                          action_horizon=2, verbose=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_unaugmented_batches_match_flight_preprocessing(self):
        from gpu_data import GPUFrames

        frames = GPUFrames(self.dataset, "cuda", cache_dir=self.cache, verbose=False)
        batch = next(frames.batches(len(frames)))
        for j in (0, 5, len(frames) - 1):
            t, i = self.dataset.samples[j]
            trial = self.dataset.trials[t]
            saved = cv2.imread(str(trial["trial_dir"] / trial["data_log"][i]["image_path"]))
            raw = np.vstack([np.zeros((110, 640, 3), np.uint8), saved])
            expected = preprocess_frame(raw, 110, (140, 252))[0]
            torch.testing.assert_close(batch["observation"][j].cpu(), expected, atol=1e-5, rtol=0)
            expected_actions = [s["action"] for s in trial["data_log"][i:i + 2]]
            np.testing.assert_allclose(batch["action_sequence"][j].cpu().numpy(), expected_actions)
        # The cache is reused on the second load.
        self.assertEqual(len(list(self.cache.glob("*.npz"))), 2)
        again = GPUFrames(self.dataset, "cuda", cache_dir=self.cache, verbose=False)
        torch.testing.assert_close(again.images, frames.images)

    def test_mirroring_flips_image_and_lateral_labels_together(self):
        from gpu_data import GPUAugment, GPUFrames

        frames = GPUFrames(self.dataset, "cuda", with_mask=True, cache_dir=self.cache, verbose=False)
        images = torch.zeros(64, 3, 140, 252, dtype=torch.uint8, device="cuda")
        images[..., :126] = 255                                   # bright left half
        masks = torch.zeros(64, 140, 252, dtype=torch.uint8, device="cuda")
        actions = torch.tensor([.2, .2, 0., 10.], device="cuda").repeat(64, 2, 1)
        quiet = GPUAugment(1.0, "cuda", seed=3, p_recolor=0, p_blur=0, p_noise=0, p_jpeg=0, p_rotate=0)
        out, labels = quiet(images, masks, actions)
        flipped = out[..., 126:].mean((1, 2, 3)) > out[..., :126].mean((1, 2, 3))
        self.assertTrue(0 < flipped.sum() < 64)
        torch.testing.assert_close(labels[flipped, :, 1], torch.full_like(labels[flipped, :, 1], -.2))
        torch.testing.assert_close(labels[flipped, :, 3], torch.full_like(labels[flipped, :, 3], -10.))
        torch.testing.assert_close(labels[~flipped], actions[~flipped])
        self.assertIsNotNone(frames.masks)

    def test_every_augmentation_branch_returns_valid_images(self):
        from gpu_data import GPUAugment, GPUFrames

        frames = GPUFrames(self.dataset, "cuda", with_mask=True, cache_dir=self.cache, verbose=False)
        for mask_augment in (0.0, 1.0):
            augment = GPUAugment(mask_augment, "cuda", seed=0, p_recolor=1, p_blur=1, p_noise=1, p_jpeg=1, p_rotate=1)
            batch = next(frames.batches(16, shuffle=True, generator=torch.Generator().manual_seed(0), augment=augment))
            images = batch["observation"] * frames.std + frames.mean
            self.assertEqual(tuple(images.shape), (16, 3, 140, 252))
            self.assertTrue(torch.isfinite(images).all())
            self.assertGreaterEqual(images.min().item(), -1e-4)
            self.assertLessEqual(images.max().item(), 1 + 1e-4)

    def test_recolouring_changes_only_the_masked_poles_hue(self):
        from gpu_data import GPUAugment, rgb_to_hsv

        images = torch.full((8, 3, 140, 252), 128, dtype=torch.uint8, device="cuda")
        images[:, 2, :, 100:140] = 220                          # blue pole in RGB
        images[:, :2, :, 100:140] = 40
        masks = torch.zeros(8, 140, 252, dtype=torch.uint8, device="cuda")
        masks[:, :, 100:140] = 255
        augment = GPUAugment(1.0, "cuda", seed=1, p_recolor=1, p_blur=0, p_noise=0, p_jpeg=0, p_rotate=0)
        recolored = augment.camera_chain(images.float() / 255, masks)
        hue, saturation, _ = rgb_to_hsv(recolored)
        pole_hues = hue[:, 70, 120]
        self.assertGreater(pole_hues.std().item(), .05)          # poles take different colours
        # The camera chain also applies a white-balance shift, so the grey background may tint
        # slightly, but it never picks up a pole colour.
        self.assertLess(saturation[:, 70, 10].max().item(), .3)


if __name__ == "__main__":
    unittest.main()
