import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import time

import numpy as np

from sim_training import live_v2
from sim_training.eval.pole_filter import CalibratedPoleTracker, configure_pole_filter


class PoleFilterTests(unittest.TestCase):
    def tearDown(self):
        live_v2.uninstall()

    def test_cbf_checks_world_poles_in_the_body_frame(self):
        tracker = CalibratedPoleTracker(10, .10)
        tracker.yaw = np.pi / 2
        called = Mock(return_value=(np.zeros(2), {}))
        policy = SimpleNamespace(mask_fn=lambda frame, color: color, cbf=SimpleNamespace(filter=called))
        configure_pole_filter(policy, tracker)
        self.assertEqual(policy.mask_fn(None, "mixed"), dict(red="red", blue="blue"))
        policy.cbf.filter([.15, 0.0], [1.0, 2.0], [[1.0, 2.3]], [0.0, .1], [.02])
        ref, origin, poles, vel, margins = called.call_args.args
        self.assertEqual(ref, [.15, 0.0])
        self.assertEqual(origin, (0.0, 0.0))
        np.testing.assert_allclose(poles, [[.3, 0.0]], atol=1e-12)
        np.testing.assert_allclose(vel, [.1, 0.0], atol=1e-12)
        self.assertEqual(margins, [.02])

    def test_same_frame_cannot_confirm_a_pole_and_colors_stay_separate(self):
        tracker = CalibratedPoleTracker(10, .10)
        masks = {color: np.zeros((16, 16), np.uint8) for color in ("red", "blue")}

        def detections(*args):
            return [dict(p=np.array([.62, .02]), P=np.eye(2)*.01, color=c, observation=None)
                    for c in ("blue", "red", "red")], True

        with patch.object(tracker, "_detections", side_effect=detections):
            tracker.update(masks, 0.0, 0.0)
            self.assertEqual(tracker.confirmed(), [])
            tracker.update(masks, 0.0, 0.0)
        self.assertCountEqual([t["color"] for t in tracker.confirmed()], ["red", "blue"])
        self.assertEqual([t["hits"] for t in tracker.confirmed()], [2, 2])

    def test_flag_loads_pose_aware_tracker_and_labels_recording(self):
        import flight_log
        import player
        import pole_flow

        @contextmanager
        def stub_pose_source(cf, target, rate, max_age, observe_pose=None, observe_xy=None):
            observe_pose(time.perf_counter(), 0, (0.0, 0.0, .54), (0.0, 0.0), 15.0)
            yield None

        argv = ["live", "--model", "rule", "--color", "mixed", "--cbf", "0", "--group", "6"]
        with patch.object(player, "position_log", stub_pose_source), \
                patch.object(player, "main") as main, redirect_stdout(StringIO()):
            live_v2.main([*argv, "--filter"])
            main.assert_called_once_with(argv)
            policy, _ = pole_flow.build_pole_policy("rule", "plain", 0.0, "mixed", "kf")
            self.assertEqual(policy.map.miss_limit, 10)
            with player.position_log(None, 3.05, 20, .5):
                yaw, height = policy.map.pose()
                self.assertAlmostEqual(yaw, np.radians(15.0))
                self.assertEqual(height, .54)
            with tempfile.TemporaryDirectory() as parent:
                directory = Path(parent) / "run_1"
                log = flight_log.FlightLog(directory, "rule", 3.05, 110)
                log.__enter__()
                log.pending.put(None)
                log.worker.join()
                self.assertEqual(json.loads((directory / "filter.json").read_text())["filter"], "calibrated_multiview")
            live_v2.uninstall()
            self.assertIs(player.position_log, stub_pose_source)
