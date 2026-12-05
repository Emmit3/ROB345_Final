import json
import tempfile
import time
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from queue import Empty, Queue
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
import torch

from analyze_il_data import labeled_video_dir
from dataloader import ACTION_KEYS, STATE_KEYS, CrazyflieILDataset
from flow_matching import flow_loss, sample_actions
from landing import DEFAULT_LANDING_DISTANCE_M, ForwardDistance, LiveDistance, recorded_landing
from model import FlowActionModel
from player import DEFAULT_NAVIGATION_SECONDS, armed_flight, drive, main, replay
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

    def test_distance_handoff_preempts_next_command_and_lands_once(self):
        distance = LiveDistance(1.0, max_age=1)
        distance.update(9.5)  # Ground estimate before the flight estimator resets.
        distance.update(4.0)
        distance.begin()
        positions = iter([4.75, 5.0])

        def next_command(timeout):
            distance.update(next(positions))
            return time.monotonic(), (.2, .1, 0, 0)

        updates = Mock()
        updates.get.side_effect = next_command
        platform, motion = Mock(), Mock()
        with patch("player.time.sleep"), armed_flight(platform, motion, .5, .2):
            crossing = drive(motion, updates, duration=10, rate=20, max_age=1, distance=distance)
        self.assertEqual(crossing, 1.0)
        self.assertEqual(motion.mock_calls, [call.take_off(.5, velocity=.2),
                         call.start_linear_motion(.2, .1, 0, 0), call.stop(), call.land(velocity=.2)])
        self.assertEqual(platform.send_arming_request.call_args_list, [call(True), call(False)])
        distance.update(4.8)
        forbidden = Mock()
        self.assertEqual(distance.check(forbidden), 1.0)
        forbidden.assert_not_called()

    def test_distance_crossing_preempts_a_stalled_camera(self):
        distance = LiveDistance(.5, max_age=1)
        distance.update(3.0)
        distance.begin()

        def camera_stalls(timeout):
            self.assertLessEqual(timeout, .051)
            distance.update(3.5)
            raise Empty

        motion, updates = Mock(), Mock()
        updates.get.side_effect = camera_stalls
        self.assertEqual(drive(motion, updates, 2, 20, 1, distance), .5)
        motion.start_linear_motion.assert_not_called()
        motion.stop.assert_called_once()

    def test_expired_or_invalid_position_blocks_navigation(self):
        with patch("landing.time.monotonic", return_value=10.0) as clock:
            distance = LiveDistance(1.0, max_age=.5)
            distance.update(0.0)
            distance.begin()
            clock.return_value = 10.6
            send = Mock()
            with self.assertRaises(TimeoutError):
                distance.check(send)
            distance.update(float("nan"))
            with self.assertRaises(ValueError):
                distance.check(send)
            send.assert_not_called()

    def test_replay_scores_only_images_before_first_crossing(self):
        path = self.data / "trial_01/data_log.json"
        log = json.loads(path.read_text())
        for entry, x in zip(log, [10, 10.25, 10.5, 9, 10.4, 10, 10, 10]):
            entry["state"]["x"] = x
        path.write_text(json.dumps(log))
        self.assertIsNone(recorded_landing(log, 1.0))
        data = CrazyflieILDataset(self.data, verbose=False)
        policy = FlowMatchingPolicy(FlowActionModel(), data.get_stats(), val_trials=[1],
                                    action_scale=.2, action_low=[0, -.2], action_high=[.2, .2], sampling_steps=1)
        args = Namespace(trial=[1], data=self.data, seed=0, land_after_m=.5, batch_size=8, video=False)
        with redirect_stdout(StringIO()), patch.object(policy, "plan_observations", wraps=policy.plan_observations) as plan:
            result = replay(args, policy)
            self.assertEqual(result["landing_events"][1], dict(frame_index=2, timestamp_s=.1, forward_m=.5))
            self.assertEqual(result["frames"], 1)
            self.assertEqual(len(plan.call_args.args[0]), 1)
            plan.reset_mock()
            args.land_after_m = .25
            result = replay(args, policy)
            self.assertEqual(result["frames"], 0)
            self.assertIsNone(result["mae"])
            plan.assert_not_called()

    def test_player_modes_default_to_distance_landing(self):
        with patch("player.FlowMatchingPolicy.from_checkpoint"), patch("player.replay") as offline, \
                patch("simulation.run_simulation") as simulated, patch("player.live") as flight:
            for mode, handler, extra in (("replay", offline, []), ("sim", simulated, []),
                                         ("live", flight, ["--group", "1"])):
                args = [mode, "--checkpoint", "example.pt", *extra]
                main(args)
                self.assertEqual(handler.call_args.args[0].land_after_m, DEFAULT_LANDING_DISTANCE_M)
                if mode in ("live", "sim"):
                    self.assertEqual(handler.call_args.args[0].seconds, DEFAULT_NAVIGATION_SECONDS)
                main([*args, "--land-after-m", "1"])
                self.assertEqual(handler.call_args.args[0].land_after_m, 1)
            main(["replay", "--checkpoint", "example.pt", "--full-trial"])
            self.assertIsNone(offline.call_args.args[0].land_after_m)

    def test_landing_starts_at_305_cm_from_hover(self):
        self.assertEqual(DEFAULT_LANDING_DISTANCE_M, 305 / 100)
        distance = ForwardDistance(DEFAULT_LANDING_DISTANCE_M, start_x=.25)
        self.assertIsNone(distance.observe(3.2999))
        self.assertAlmostEqual(distance.observe(3.30), 3.05)
        self.assertAlmostEqual(distance.observe(3.28), 3.05)


if __name__ == "__main__":
    unittest.main()
