"""Tests for the pole-flow policy flags (--model / --rules / --cbf), LivePoleFlow's decision record,
and the live decision window."""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import player
import safety_filter
from live_view import LiveView, draw, read_message, write_message
from pole_flow import LivePoleFlow, build_pole_policy, pole_policy_problem
from rule_policy import RulePolicy


class FakeRule:
    """Stands in for RulePolicy: dodges left on every frame."""
    stats = {"crop_top": 110}

    def __init__(self):
        self.side, self.last = None, {}

    def reset(self, seed=None):
        self.side = None

    def observe_state(self, x, y):
        pass

    def plan_frame(self, frame_bgr):
        self.side, self.last = 1, {"mode": "dodge", "runs": []}
        return np.array([[0.2, 0.2, 0.0, 0.0]], np.float32)


class PolicyFlagTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_rules_do_not_apply_to_the_rule_alone(self):
        self.assertIsNone(pole_policy_problem("rule", "plain", None))
        self.assertIn("--rules", pole_policy_problem("rule", "guard", None))

    def test_model_must_be_an_existing_pole_flow_checkpoint(self):
        self.assertIn("no such checkpoint", pole_policy_problem(str(self.root / "missing.pt"), "plain", None))
        older = self.root / "older.pt"
        torch.save({"stats": {}, "model": {}, "model_config": {}}, older)
        self.assertIn("not a pole-flow checkpoint", pole_policy_problem(str(older), "plain", None))
        pole_flow = self.root / "pole.pt"
        torch.save({"config": {}, "model": {}}, pole_flow)
        self.assertIsNone(pole_policy_problem(str(pole_flow), "commit", 0.1))

    def test_cbf_clearance_must_be_a_distance(self):
        self.assertIn("--cbf", pole_policy_problem("rule", "plain", -0.1))
        self.assertIn("--cbf", pole_policy_problem("rule", "plain", float("nan")))
        self.assertIsNone(pole_policy_problem("rule", "plain", 0.0))

    def test_cbf_wraps_the_rule_with_the_given_clearance(self):
        policy, inner = build_pole_policy("rule", "plain", 0.1, "blue", "kf")
        self.assertIsInstance(inner, RulePolicy)
        self.assertIsInstance(policy, safety_filter.SafePolicy)
        self.assertIs(policy.policy, inner)
        self.assertAlmostEqual(policy.cbf.D, safety_filter.POLE_RADIUS + safety_filter.GUARD_RADIUS + 0.1)

    def test_no_cbf_flies_the_rule_directly(self):
        policy, inner = build_pole_policy("rule", "plain", None, "blue", "kf")
        self.assertIs(policy, inner)
        self.assertIsInstance(policy, RulePolicy)


class DecisionRecordTests(unittest.TestCase):
    def test_latest_covers_the_ground_and_only_navigation_is_traced(self):
        live = LivePoleFlow(FakeRule(), rate=15)
        live.observe_xy(1.0, 2.0)
        live.plan_frame(None)
        self.assertEqual(live.latest["phase"], "ground")
        self.assertIsNone(live.latest["pos"])
        self.assertEqual(live.latest["mode"], "dodge")
        self.assertEqual(live.latest["side"], 1)
        self.assertNotIn("cbf", live.latest)          # no safety filter: nothing to label as CBF
        self.assertEqual(live.trace, [])
        with redirect_stdout(StringIO()):
            live.begin()
        live.observe_xy(1.5, 2.25)
        live.plan_frame(None)
        self.assertEqual(live.latest["phase"], "navigating")
        self.assertEqual(live.latest["pos"], [0.5, 0.25])
        self.assertEqual(live.trace, [live.latest])

    def test_cbf_record_keeps_request_output_and_rule_mode(self):
        policy, _ = build_pole_policy("rule", "plain", 0.1, "blue", "kf")
        live = LivePoleFlow(policy, rate=15)
        live.plan_frame(np.zeros((480, 640, 3), np.uint8))
        cbf = live.latest["cbf"]
        self.assertEqual(cbf["ref"], cbf["out"])      # no poles in a black frame: the filter passes it through
        self.assertFalse(cbf["active"])
        self.assertEqual(live.latest["mode"], "straight")


class LiveFlagTests(unittest.TestCase):
    def fly(self, *flags):
        with patch("player.live") as flight, patch("player.exit_when_done"), redirect_stdout(StringIO()):
            player.main(["live", *flags])
        return flight.call_args.args

    def test_rule_with_cbf_flies_a_filtered_rule_and_records_by_default(self):
        args, policy = self.fly("--model", "rule", "--cbf", "0.1", "--color", "blue", "--group", "4")
        self.assertIsInstance(policy, LivePoleFlow)
        self.assertIsInstance(policy.policy, safety_filter.SafePolicy)
        self.assertIsInstance(policy.policy.policy, RulePolicy)
        self.assertAlmostEqual(policy.policy.cbf.D, safety_filter.POLE_RADIUS + safety_filter.GUARD_RADIUS + 0.1)
        self.assertEqual(args.eval_out, Path(player.__file__).resolve().parent / "runs" / "real" / "pole-flow")

    def test_invalid_policy_flags_stop_before_flying(self):
        with tempfile.TemporaryDirectory() as folder:
            older = Path(folder) / "older.pt"
            torch.save({"stats": {}, "model": {}}, older)
            for flags in (["--model", "rule", "--rules", "guard"], ["--model", str(older)],
                          ["--model", "rule", "--cbf", "-1"]):
                with self.subTest(flags=flags), patch("player.live") as flight, \
                        redirect_stdout(StringIO()), patch("sys.stderr", StringIO()):
                    with self.assertRaises(SystemExit):
                        player.main(["live", *flags, "--group", "4"])
                    flight.assert_not_called()

    def test_flight_log_accepts_the_rule_as_model(self):
        from flight_log import FlightLog
        log = FlightLog(Path("unused"), "rule", 3.05, 110)
        self.assertEqual(log.checkpoint, {"checkpoint": "rule", "checkpoint_sha256": None})

    def test_old_model_flags_are_gone_from_live(self):
        for flags in (["--checkpoint", "x.pt"], ["--pole-flow"], ["--rule-only"], ["--clearance", "0.1"],
                      ["--samples", "2"], ["--noise", "fixed"]):
            with self.subTest(flags=flags), patch("sys.stderr", StringIO()), self.assertRaises(SystemExit):
                player.main(["live", "--model", "rule", "--group", "4", *flags])


def camera_jpeg():
    frame = np.full((480, 640, 3), 90, np.uint8)
    frame[150:400, 300:330] = (200, 80, 20)           # a blue pole (BGR)
    return cv2.imencode(".jpg", frame)[1].tobytes()


VIEW_CONFIG = dict(title="rule  cbf 0.10", color="blue", crop_top=110, land_after_m=3.05, keep_out_m=0.273)


class LiveViewTests(unittest.TestCase):
    def test_messages_survive_the_pipe_framing(self):
        pipe = BytesIO()
        write_message(pipe, {"a": 1, "jpeg": b"\x00\xff"})
        write_message(pipe, None)
        pipe.seek(0)
        self.assertEqual(read_message(pipe), {"a": 1, "jpeg": b"\x00\xff"})
        self.assertIsNone(read_message(pipe))
        with self.assertRaises(EOFError):
            read_message(pipe)

    def test_draw_shows_a_cbf_step(self):
        record = {"t": 1.0, "phase": "navigating", "pos": [0.72, 0.88], "cmd": [0.0, -0.04], "side": 1,
                  "mode": "commit",
                  "cbf": {"active": True, "feasible": False, "h_min": -0.016, "poles": [[1.08, 0.74], [0.91, 1.23]],
                          "margins": [0.12, 0.09], "ref": [0.2, -0.2], "out": [0.0, -0.04]}}
        state = {}
        image = draw(dict(jpeg=camera_jpeg(), command=(0.0, -0.04, 0.0, 0.0), latency_s=0.038, record=record),
                     VIEW_CONFIG, state)
        self.assertEqual(image.shape, (640, 1040, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(state["trail"], [(0.72, 0.88)])

    def test_draw_before_the_first_decision_and_without_cbf(self):
        config = dict(VIEW_CONFIG, keep_out_m=None)
        image = draw(dict(jpeg=camera_jpeg(), command=(0.2, 0.0, 0.0, 0.0), latency_s=0.02, record=None), config, {})
        self.assertEqual(image.shape, (640, 1040, 3))
        ground = {"t": 0.5, "phase": "ground", "pos": None, "cmd": [0.2, 0.0], "side": 0, "mode": "straight"}
        image = draw(dict(jpeg=camera_jpeg(), command=(0.2, 0.0, 0.0, 0.0), latency_s=0.02, record=ground),
                     config, {})
        self.assertEqual(image.shape, (640, 1040, 3))

    def test_a_viewer_that_cannot_start_never_touches_the_flight(self):
        with patch("live_view.subprocess.Popen", side_effect=OSError("no display")), \
                redirect_stdout(StringIO()) as printed:
            view = LiveView(VIEW_CONFIG)
            view.show({"record": None})
            view.close()
        self.assertIn("flying without it", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
