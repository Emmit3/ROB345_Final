import json
import tempfile
import time
import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
import torch

from analyze_il_data import labeled_video_dir
from dataloader import ACTION_KEYS, STATE_KEYS, CrazyflieILDataset
from flow_matching import flow_loss, sample_actions
from model import FlowActionModel
from player import armed_flight, drive
from policy import FlowMatchingPolicy


class PolicyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "image_data"
        self.actions = [[0, 0], [.2, .2], [.2, -.2], [.2, 0],
                        [0, -.2], [0, .2], [.2, 0], [0, 0]]
        for number, crop in [(1, 80), (2, 110)]:
            trial = self.data / f"trial_{number:02d}"
            (trial / "images").mkdir(parents=True)
            frame = np.zeros((480 - crop, 640, 3), dtype=np.uint8)
            frame[:, :200, 2] = 220
            self.assertTrue(cv2.imwrite(str(trial / "images/frame.jpg"), frame))
            times = [0, .05, .10, .15, .40, .45, .50, .55]
            log = [dict(timestamp=t, image_path="images/frame.jpg", action=[*a, 0, 0],
                        state=dict.fromkeys(STATE_KEYS, 0)) for t, a in zip(times, self.actions)]
            (trial / "data_log.json").write_text(json.dumps(log))
            (trial / "metadata.json").write_text(json.dumps(dict(crop_top=crop, collection_rate_hz=20)))

    def test_windows_respect_gaps_trim_trial_boundaries_and_mirroring(self):
        dataset = CrazyflieILDataset(self.data, augment=True, action_horizon=3, verbose=False)
        self.assertEqual(dataset.samples, [(0, 1), (0, 4), (1, 1), (1, 4)])
        with patch("dataloader.random.random", return_value=0):
            sample = dataset[0]
        expected = torch.tensor([[.2, -.2, 0, 0], [.2, .2, 0, 0], [.2, 0, 0, 0]])
        torch.testing.assert_close(sample["action_sequence"], expected)
        torch.testing.assert_close(sample["action"], expected[0])

    def test_reloaded_policy_matches_raw_camera_and_recorded_crop(self):
        dataset = CrazyflieILDataset(self.data, verbose=False)
        model = FlowActionModel(horizon=3)
        checkpoint = self.root / "policy.pt"
        torch.save(dict(model=model.state_dict(), model_config=dict(horizon=3), stats=dataset.get_stats(),
                        policy_config=dict(action_scale=.2, action_low=[0, -.2], action_high=[.2, .2],
                                           sampling_steps=4), val_trials=[2], action_keys=ACTION_KEYS), checkpoint)
        policy = FlowMatchingPolicy.from_checkpoint(checkpoint, "cpu")
        saved = cv2.imread(str(self.data / "trial_01/images/frame.jpg"))
        raw = cv2.copyMakeBorder(saved, 80, 0, 0, 0, cv2.BORDER_CONSTANT)
        torch.manual_seed(42)
        plan = policy.plan_frame(raw)
        generator = torch.Generator().manual_seed(42)
        replay = policy.plan_observations(dataset[0]["observation"][None], generator)[0]
        np.testing.assert_allclose(plan, replay.numpy())
        self.assertEqual(plan.shape, (3, 4))
        self.assertTrue(np.all((plan[:, 0] >= 0) & (plan[:, 0] <= .2)))
        self.assertTrue(np.all(np.abs(plan[:, 1]) <= .2))
        self.assertTrue(np.all(plan[:, 2:] == 0))
        with self.assertRaises(ValueError):
            policy.plan_frame(saved)
        self.assertEqual(labeled_video_dir(self.data / "trial_01"),
                         self.root.resolve() / "labeled_videos/image_data/trial_01")

    def test_flow_direction_and_euler_integration(self):
        torch.manual_seed(7)
        target = torch.tensor([[[1., -1.]], [[1., 0.]]])

        def exact_field(expert, mixed, time):
            return (expert - mixed) / (1 - time.unsqueeze(-1))

        self.assertLess(flow_loss(exact_field, target, target).item(), 1e-10)
        field = Mock(horizon=1)
        field.encoder.return_value = target
        field.velocity.side_effect = lambda features, actions, t: torch.ones_like(actions)
        seed = 42
        initial = torch.randn(target.shape, generator=torch.Generator().manual_seed(seed))
        sampled = sample_actions(field, target, 4, torch.Generator().manual_seed(seed))
        torch.testing.assert_close(sampled, initial + 1)
        field.encoder.assert_called_once()
        self.assertEqual(field.velocity.call_count, 4)

    def test_stale_command_lands_and_disarms(self):
        updates = Queue()
        updates.put((time.monotonic() - 5, (.2, 0, 0, 0)))
        platform, motion = Mock(), Mock()
        with patch("player.time.sleep"), self.assertRaises(TimeoutError):
            with armed_flight(platform, motion, .5, .2):
                drive(motion, updates, duration=1, rate=20, max_age=.5)
        motion.start_linear_motion.assert_not_called()
        motion.land.assert_called_once()
        self.assertEqual(platform.send_arming_request.call_args_list, [call(True), call(False)])


if __name__ == "__main__":
    unittest.main()
