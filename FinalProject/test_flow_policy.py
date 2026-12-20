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
from flight_log import FlightLog
from landing import DEFAULT_LANDING_DISTANCE_M, ForwardDistance, LiveDistance, recorded_landing
from model import FlowActionModel
from player import DEFAULT_NAVIGATION_SECONDS, armed_flight, drive, main, next_run_dir, replay
from policy import FlowMatchingPolicy, SteadyPolicy
from real_eval import add_motion, heading_gap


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

    def test_pole_mask_uses_the_image_crop_and_preserves_mirrored_labels(self):
        trial = self.data / "trial_01"
        (trial / "masks").mkdir()
        mask = np.zeros((400, 640), dtype=np.uint8)
        mask[30:, :200] = 255
        self.assertTrue(cv2.imwrite(str(trial / "masks/frame.png"), mask))
        dataset = CrazyflieILDataset(self.data, augment=True, image_size=(37, 64),
                                     mask_augment=1, action_horizon=3, verbose=False)

        def recolor(frames, masks, rng):
            np.testing.assert_array_equal(masks[0][:, :20], 255)
            np.testing.assert_array_equal(masks[0][:, 20:], 0)
            self.assertEqual(frames[0].shape[:2], masks[0].shape)
            frames[0][masks[0] > 0] = (0, 255, 0)
            return frames, {}

        with patch.object(dataset, "clip_augment", side_effect=recolor), patch("dataloader.random.random", return_value=0):
            sample = dataset[0]
        self.assertGreater(sample["observation"][1, 0, -1], 2)
        self.assertLess(sample["observation"][1, 0, 0], 0)
        torch.testing.assert_close(sample["action_sequence"][:, 1], torch.tensor([-.2, .2, 0]))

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

    def test_sampler_starts_from_given_noise(self):
        field = Mock(horizon=1)
        field.encoder.return_value = torch.zeros(1, 4)
        field.velocity.side_effect = lambda features, actions, t: torch.ones_like(actions)
        noise = torch.tensor([[[.3, -.5]]])
        torch.testing.assert_close(sample_actions(field, torch.zeros(1, 3, 2, 2), 4, noise=noise), noise + 1)

    def test_steady_policy_fixes_noise_and_filters_commands(self):
        inner = Mock(seed=3)
        inner.model.horizon = 1
        inner.plan_frame.side_effect = [np.array([[.2, .2, 0, 0]]), np.array([[.2, -.2, 0, 0]])]
        steady = SteadyPolicy(inner, smoothing=.75)
        first, second = steady.plan_frame("a"), steady.plan_frame("b")
        np.testing.assert_allclose(first, [[.2, .2, 0, 0]])
        np.testing.assert_allclose(second, [[.2, .1, 0, 0]])     # .75 * .2 + .25 * -.2
        noises = [c.args[2] for c in inner.plan_frame.call_args_list]
        self.assertIs(noises[0], noises[1])                       # the same draw on every frame
        steady.reset(3)
        torch.testing.assert_close(steady.noise, noises[0])       # the same seed gives the same draw
        self.assertIsNone(steady.previous)
        self.assertIsNone(SteadyPolicy(inner, noise="fresh").noise)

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

    def test_direction_angles_share_the_drones_heading(self):
        row = dict(policy_action=[.2, 0, 0, 0], pilot_action=[0, .2, 0, 0])
        add_motion(row, (0, .2), 90)  # World +y is forward for this heading.
        np.testing.assert_allclose(row["measured_body_velocity_mps"], [.2, 0], atol=1e-8)
        self.assertAlmostEqual(row["policy_to_motion_deg"], 0)
        self.assertEqual(row["policy_to_pilot_deg"], 90)
        self.assertEqual(heading_gap([-.2, 0], [.2, 0]), 180)
        self.assertIsNone(heading_gap([.0001, 0], [.2, 0]))
        add_motion(row, (float("nan"), 0), 0)
        self.assertIsNone(row["measured_body_velocity_mps"])
        self.assertIsNone(row["policy_to_motion_deg"])

    def test_review_covers_idle_frames_and_stops_proposals_at_handoff(self):
        path = self.data / "trial_01/data_log.json"
        log = json.loads(path.read_text())
        for i, entry in enumerate(log):
            entry["state"].update(x=.5 if i == 3 else 0, vx=0, vy=.2, yaw=90)
        path.write_text(json.dumps(log))
        checkpoint = self.root / "fixture.pt"
        checkpoint.touch()
        dataset = CrazyflieILDataset(self.data, verbose=False)
        policy = FlowMatchingPolicy(FlowActionModel(), dataset.get_stats(), val_trials=[1],
                                    action_scale=.2, action_low=[0, -.2], action_high=[.2, .2], sampling_steps=1)
        args = Namespace(data=self.data, trial=[1], seed=0, batch_size=4, land_after_m=.5,
                         video=True, checkpoint=checkpoint, eval_out=self.root / "review")
        with redirect_stdout(StringIO()):
            metrics = replay(args, policy)
        self.assertEqual(metrics["frames"], 2)
        directory = args.eval_out / "trial_01"
        rows = [json.loads(s) for s in (directory / "decisions.jsonl").read_text().splitlines()]
        self.assertEqual([r["frame_index"] for r in rows], list(range(8)))
        self.assertFalse(rows[0]["scored"])
        self.assertTrue(all(r["policy_action"] is not None for r in rows[:3]))
        self.assertTrue(all(r["phase"] == "after_handoff" and r["policy_action"] is None for r in rows[3:]))
        np.testing.assert_allclose(rows[0]["measured_body_velocity_mps"], [.2, 0], atol=1e-8)
        video = cv2.VideoCapture(str(directory / "decisions.mp4"))
        try:
            self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), len(rows))
            self.assertTrue(video.read()[0])
        finally:
            video.release()
        slider = [1]
        def set_frame(_, window, index):
            slider[0] = index
        display = Mock()
        step = Mock(side_effect=set_frame)
        with patch.multiple("real_eval.cv2", namedWindow=Mock(), resizeWindow=Mock(), createTrackbar=Mock(),
                            getTrackbarPos=lambda *_: slider[0], setTrackbarPos=step, imshow=display,
                            waitKeyEx=Mock(side_effect=[ord("d"), ord("d"), ord("a"), ord("q")]),
                            getWindowProperty=Mock(return_value=1), destroyWindow=Mock()), \
                patch("player.FlowMatchingPolicy.from_checkpoint") as load_checkpoint:
            main(["review", str(directory), "--frame", "1"])
        self.assertEqual([op.args[-1] for op in step.call_args_list], [2, 3, 2])
        self.assertEqual(display.call_count, 4)
        load_checkpoint.assert_not_called()

    def test_pause_and_resume_keep_the_split_and_finished_epochs(self):
        from train import main as train_main, train_epoch
        run = self.root / "run"
        reference = self.root / "uninterrupted"
        split = self.root / "split.json"
        split.write_text(json.dumps(dict(train_trials=[1], val_trials=[2], test_trials=[])))
        options = ["--data", str(self.data), "--split", str(split), "--device", "cpu", "--batch-size", "8"]

        def request_during_epoch(*args):
            with patch("train.default_device", side_effect=AssertionError("Pausing does not need a device")):
                train_main(["--pause", str(run)])
                train_main(["--pause", str(run)])
            self.assertTrue((run / "PAUSE").is_file())
            return train_epoch(*args)

        with redirect_stdout(StringIO()):
            with patch("train.train_epoch", side_effect=request_during_epoch) as epoch:
                train_main([*options, "--out", str(run), "--epochs", "3"])
                epoch.assert_called_once()
            self.assertFalse((run / "PAUSE").exists())
            train_main(["--resume", str(run), "--pause-after", "2", "--device", "cpu"])
            train_main([*options, "--out", str(reference), "--epochs", "2"])
        state = torch.load(run / "latest.pt", weights_only=True)
        expected = torch.load(reference / "latest.pt", weights_only=True)
        self.assertEqual([m["epoch"] for m in state["history"]], [1, 2])
        self.assertEqual(state["current"]["train_trials"], [1])
        self.assertEqual(state["best"]["epoch"], expected["best"]["epoch"])
        torch.testing.assert_close(state["current"]["model"], expected["current"]["model"], rtol=0, atol=0)
        torch.testing.assert_close(state["optimizer"]["state"], expected["optimizer"]["state"], rtol=0, atol=0)

    def test_live_log_pairs_only_sent_frame_with_prior_estimator_sample(self):
        checkpoint = self.root / "fixture.pt"
        checkpoint.touch()
        directory = self.root / "flight"
        motion, platform, updates = Mock(), Mock(), Mock()
        distance = LiveDistance(3.05, max_age=1)
        image = np.full((480, 640, 3), 135, np.uint8)
        ok, jpeg = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        positions = iter([.1, 3.06])
        with FlightLog(directory, checkpoint, 3.05, 110) as recording:
            distance.update(0)
            recording.pose(time.perf_counter() - .01, 100, (0, 0, .5), (0, 0), 90)
            recording.begin(distance.begin())

            def packet(timeout):
                x = next(positions)
                distance.update(x)
                captured = time.perf_counter()
                recording.pose(captured - .00001, 101, (x, 0, .5), (0, .2), 90)
                recording.pose(captured + .02, 102, (x, .8, .5), (.2, 0), 90)
                return captured, (.2, 0, 0, 0), jpeg.tobytes()

            updates.get.side_effect = packet
            with patch("player.time.sleep"), armed_flight(platform, motion, .5, .2, recording.event):
                crossing = drive(motion, updates, 2, 20, 1, distance, recording, clock=time.perf_counter)
                recording.event("navigation_end", reason="distance", forward_m=crossing)
        motion.start_linear_motion.assert_called_once_with(.2, 0, 0, 0)
        motion.land.assert_called_once()
        rows = [json.loads(s) for s in (directory / "decisions.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["position_m"], [.1, 0, .5])
        self.assertAlmostEqual(row["policy_to_motion_deg"], 0)
        self.assertGreaterEqual(row["pose_age_s"], 0)
        np.testing.assert_array_equal(cv2.imread(str(directory / row["image_path"])), image)
        summary = json.loads((directory / "summary.json").read_text())
        self.assertEqual(summary["navigation_end"]["reason"], "distance")
        self.assertTrue(summary["landing_call_returned"] and summary["disarm_request_returned"])

    def test_recorder_failure_still_lands_and_disarms(self):
        motion, platform, updates, recording = Mock(), Mock(), Mock(), Mock()
        updates.get.side_effect = lambda timeout: (time.monotonic(), (.2, 0, 0, 0), b"frame")
        recording.sent.side_effect = OSError("disk failure")
        with patch("player.time.sleep"), self.assertRaisesRegex(OSError, "disk failure"):
            with armed_flight(platform, motion, .5, .2):
                drive(motion, updates, 2, 20, 1, evaluation=recording)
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
        with patch("player.FlowMatchingPolicy.from_checkpoint") as load, patch("player.replay") as offline, \
                patch("simulation.run_simulation") as simulated, patch("player.live") as flight, \
                patch("player.exit_when_done"):
            load.return_value.model.horizon = 1
            for mode, handler, args in (("replay", offline, ["replay", "--checkpoint", "example.pt"]),
                                        ("sim", simulated, ["sim", "--checkpoint", "example.pt"]),
                                        ("live", flight, ["live", "--model", "rule", "--group", "1"])):
                main(args)
                self.assertEqual(handler.call_args.args[0].land_after_m, DEFAULT_LANDING_DISTANCE_M)
                if mode in ("live", "sim"):
                    self.assertEqual(handler.call_args.args[0].seconds, DEFAULT_NAVIGATION_SECONDS)
                main([*args, "--land-after-m", "1"])
                self.assertEqual(handler.call_args.args[0].land_after_m, 1)
            main(["replay", "--checkpoint", "example.pt", "--full-trial"])
            self.assertIsNone(offline.call_args.args[0].land_after_m)

    def test_steady_policy_commits_to_each_plan(self):
        inner = Mock(seed=0)
        inner.model.horizon = 8
        plans = [np.arange(8.)[:, None] * [1, 0, 0, 0], 100 + np.arange(8.)[:, None] * [1, 0, 0, 0]]
        inner.plan_frame.side_effect = plans
        now = [0.0]
        steady = SteadyPolicy(inner, smoothing=0, execute=3, skip=1, rate=20, clock=lambda: now[0])
        used = []
        for tick in range(6):
            now[0] = tick / 20
            used.append(steady.plan_frame("frame")[0][0])
        # Steps 1-3 of the first plan (step 0 is skipped for latency), then steps 1-3 of the second.
        self.assertEqual(used, [1, 2, 3, 101, 102, 103])
        self.assertEqual(inner.plan_frame.call_count, 2)
        steady.reset(0)
        self.assertIsNone(steady.plan)
        with self.assertRaises(ValueError):
            SteadyPolicy(inner, execute=8, skip=1)        # would run past the end of the plan

    def test_decisive_plan_commits_to_a_full_dodge(self):
        from policy import decisive_plan
        def plans(*lateral):                       # one-step plans with these vy values
            return np.array([[[.2, vy, 0, 0]] for vy in lateral])
        plan, side = decisive_plan(plans(.02, .08, .15, .2, -.1, 0, .01, -.03), support=2)
        self.assertEqual((side, plan[0][1]), (+1, .2))           # 3 vote left: fly the strongest left
        plan, side = decisive_plan(plans(.1, .12, -.15, -.2, -.18, 0, 0, 0), committed=+1, support=2)
        self.assertEqual((side, plan[0][1]), (+1, .12))          # right has more votes, left still backed
        plan, side = decisive_plan(plans(.1, -.15, -.2, -.18, 0, 0, 0, 0), committed=+1, support=2)
        self.assertEqual((side, plan[0][1]), (-1, -.2))          # left lost its support: switch
        plan, side = decisive_plan(plans(.06, .01, -.02, 0, -.04, .03, 0, -.01), support=2)
        self.assertEqual((side, plan[0][1]), (None, 0))          # nothing to dodge: straightest sample
        plan, side = decisive_plan(plans(.08, .1, .2, .15, -.1, 0, 0, 0))
        self.assertEqual((side, plan[0][1]), (None, 0))          # default needs 5 of 8: 4 is not enough

    def test_label_lag_shifts_commands_earlier(self):
        plain = CrazyflieILDataset(self.data, trial_numbers=[1], trim_idle=False, verbose=False)
        lagged = CrazyflieILDataset(self.data, trial_numbers=[1], trim_idle=False, verbose=False, label_lag=2)
        original = [e["action"] for e in plain.trials[0]["data_log"]]
        shifted = [e["action"] for e in lagged.trials[0]["data_log"]]
        self.assertEqual(shifted[:-2], original[2:])
        self.assertEqual(shifted[-2:], [original[-1]] * 2)

    def test_key_change_weights_and_weight_average(self):
        from train import WeightEMA, key_change_weights
        dataset = CrazyflieILDataset(self.data, trial_numbers=[1], trim_idle=False, verbose=False)
        weights = key_change_weights(dataset, radius=0, weight=3.0)
        lateral = [e["action"][1] for e in dataset.trials[0]["data_log"]]
        expected = [3.0 if i > 0 and lateral[i] != lateral[i - 1] else 1.0 for _, i in dataset.samples]
        self.assertEqual(weights.tolist(), expected)
        layer = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(layer.weight)
        ema = WeightEMA(layer, max_decay=0.5)
        with torch.no_grad():
            layer.weight.fill_(1.0)
        ema.update()                                      # decay min(0.5, 2/11) = 2/11
        self.assertAlmostEqual(ema.shadow["weight"].item(), 9 / 11, places=6)
        with ema.applied():
            self.assertAlmostEqual(layer.weight.item(), 9 / 11, places=6)
        self.assertEqual(layer.weight.item(), 1.0)        # raw weights restored for training

    def test_live_eval_out_numbers_each_flight(self):
        parent = self.root / "live"
        self.assertEqual(next_run_dir(parent), parent / "run_01")  # parent need not exist yet
        for name in ("run_01", "run_03", "run_x", "notes"):
            (parent / name).mkdir(parents=True)
        (parent / "run_07").touch()  # a stray file is not a run
        self.assertEqual(next_run_dir(parent), parent / "run_04")

    def test_flight_results_scores_only_marked_flown_runs(self):
        from flight_results import flight_row, mark, wilson
        def flight(name, events, end=None):
            run = self.root / "eval" / name
            run.mkdir(parents=True)
            (run / "summary.json").write_text(json.dumps(dict(
                mode="live_closed_loop", checkpoint="runs/x/m/best.pt", navigation_origin_m=[0, 0, .5],
                navigation_end=end)))
            (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            (run / "telemetry.jsonl").write_text(json.dumps(dict(t_s=2, position_m=[1, -.3, .5])) + "\n")
            return run
        start = dict(event="navigation_start", t_s=1)
        done = dict(event="navigation_end", t_s=11, reason="distance", forward_m=3.06)
        crashed = flight("run_01", [])
        clean, hit = flight("run_02", [start, done], done), flight("run_03", [start, done], done)
        self.assertEqual(flight_row(crashed)["end"], "not flown")
        self.assertIsNone(flight_row(clean)["success"])          # unmarked flights are not scored
        with redirect_stdout(StringIO()):
            mark(clean, "slalom", 0, False, None)
            mark(hit, "slalom", 1, False, None)
            mark(crashed, "slalom", 0, False, None)
        row = flight_row(clean)
        self.assertTrue(row["success"])
        self.assertAlmostEqual(row["lateral"], .3)
        self.assertAlmostEqual(row["seconds"], 10)
        self.assertFalse(flight_row(hit)["success"])             # reached the line but touched a pole
        self.assertIsNone(flight_row(crashed)["success"])        # never took off, even when marked
        low, high = wilson(4, 5)
        self.assertAlmostEqual(low, .376, places=3)
        self.assertAlmostEqual(high, .964, places=3)

    def test_landing_starts_at_305_cm_from_hover(self):
        self.assertEqual(DEFAULT_LANDING_DISTANCE_M, 305 / 100)
        distance = ForwardDistance(DEFAULT_LANDING_DISTANCE_M, start_x=.25)
        self.assertIsNone(distance.observe(3.2999))
        self.assertAlmostEqual(distance.observe(3.30), 3.05)
        self.assertAlmostEqual(distance.observe(3.28), 3.05)


if __name__ == "__main__":
    unittest.main()
