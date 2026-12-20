"""Tests for sim_training/live_v2.py (no camera, no radio, no window).

    .venv/Scripts/python.exe -m unittest sim_training.tests.test_live_v2 -v
"""
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import sim_training.live_v2 as L
import augmentation.augment as augment
from sim_training.eval.track_expiry import VisibleMissPoleTracker
from sim_training.scene import masker
from pole_features import mask_features

ROOT = L.ROOT
BEST = {k: json.loads(L.TUNE_FILE.read_text(encoding="utf-8"))["best"][k] for k in L.PARAM_KEYS}


def synthetic_frame():
    frame = np.full((480, 640, 3), 90, np.uint8)
    frame[:110] = (255, 0, 0)                      # pole-blue above the crop: must never reach the mask
    frame[150:440, 300:330] = (200, 80, 20)        # a blue pole
    frame[150:440, 330:338] = (150, 120, 105)      # its shaded edge: blue hue, S ~76 (< v1's 80, >= v2's 60)
    return frame


def course_frame(*colors):
    frame = np.full((480, 640, 3), (42, 96, 53), np.uint8)
    samples = {"blue": (200, 80, 20), "red": (80, 65, 200)}
    for color, left in zip(colors, (246, 362)):
        frame[125:427, left:left + 31] = samples[color]
    return frame


class PreviewCapture:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.released = False

    def read(self):
        frame = next(self.frames, None)
        return frame is not None, frame

    def release(self):
        self.released = True


def live_frame(trial, index):
    """A recorded image padded back to the 480-row camera frame, plus its colour and live-crop image."""
    d = ROOT / "il_dataset" / f"trial_{trial:02d}"
    crop = int(json.loads((d / "metadata.json").read_text())["crop_top"])
    color = (d / "masks" / "pole_color.txt").read_text().strip()
    img = cv2.imread(str(d / json.loads((d / "data_log.json").read_text())[index]["image_path"]))
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[480 - img.shape[0]:] = img
    return frame, color, img[max(0, 110 - crop):]


class LauncherTests(unittest.TestCase):
    def tearDown(self):
        L.uninstall()

    def test_masker_flag_is_removed_and_the_rest_passes_unchanged(self):
        argv = ["live", "--model", "rule", "--cbf", "0.10", "--color", "blue", "--group", "6", "--camera", "0"]
        self.assertEqual(L.split_argv(argv), ("v2", argv))
        self.assertEqual(L.split_argv(["--masker", "v1", *argv]), ("v1", argv))
        self.assertEqual(L.split_argv([*argv[:3], "--masker=v1", *argv[3:]]), ("v1", argv))
        for bad in (["--masker"], ["--masker", "v3"]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                L.split_argv(bad)

    def test_v2_patches_every_live_binding_and_uninstall_restores_them(self):
        import live_view
        import pole_flow
        patched = L.install("v2", BEST)
        fn = augment.pole_mask_hsv
        self.assertIsNot(fn, L.V1)
        self.assertEqual(fn.params, BEST)
        self.assertIs(pole_flow.pole_mask_hsv, fn)
        self.assertIs(live_view.pole_mask_hsv, fn)
        self.assertIs(masker.pole_mask_hsv, L.V1)       # v2's seeds stay the original mask
        self.assertIn("pole_flow.pole_mask_hsv", patched)
        L.uninstall()
        for mod in (augment, pole_flow, live_view, masker):
            self.assertIs(mod.pole_mask_hsv, L.V1)
        self.assertIs(live_view.subprocess, subprocess)

    def test_a_module_first_imported_under_v2_is_reset_by_uninstall(self):
        import types
        L.install("v2", BEST)
        late = types.ModuleType("late_import_probe")
        late.__file__ = str(ROOT / "late_import_probe.py")
        late.pole_mask_hsv = augment.pole_mask_hsv          # what `from augmentation.augment import ...` binds now
        sys.modules[late.__name__] = late
        try:
            L.uninstall()
            self.assertIs(late.pole_mask_hsv, L.V1)
        finally:
            del sys.modules[late.__name__]

    def test_v1_leaves_the_mask_alone(self):
        import pole_flow
        L.install("v1")
        self.assertIs(augment.pole_mask_hsv, L.V1)
        self.assertIs(pole_flow.pole_mask_hsv, L.V1)

    def test_drop_in_matches_the_original_contract(self):
        L.install("v2", BEST)
        crop = synthetic_frame()[110:]
        ref, out = L.V1(crop, "blue"), augment.pole_mask_hsv(crop, "blue")
        self.assertEqual((out.shape, out.dtype), (ref.shape, ref.dtype))
        self.assertTrue(set(np.unique(out)) <= {0, 255})
        self.assertFalse(((ref > 0) & (out == 0)).any())          # a superset of the v1 mask
        self.assertGreater((out > 0).sum(), (ref > 0).sum())      # and it adds the faint edge
        np.testing.assert_array_equal(out, masker.pole_mask_v2(crop, "blue", **BEST))
        with self.assertRaises(ValueError):
            augment.pole_mask_hsv(crop, "blue", min_area=10)

    def test_the_policy_stack_built_by_player_masks_the_crop_with_v2(self):
        L.install("v2", BEST)
        from pole_flow import build_pole_policy
        policy, rule = build_pole_policy("rule", "plain", 0.10, "blue", "kf")
        self.assertIs(policy.mask_fn, augment.pole_mask_hsv)
        frame = synthetic_frame()
        np.testing.assert_array_equal(rule.features(frame),
                                      mask_features(masker.pole_mask_v2(frame[110:], "blue", **BEST)))
        seen = []
        update = policy.map.update
        policy.map.update = lambda m, *a, **k: (seen.append(m), update(m, *a, **k))[1]
        policy.plan_frame(frame)
        np.testing.assert_array_equal(seen[0], masker.pole_mask_v2(frame[110:], "blue", **BEST))

    def test_the_window_process_is_started_through_the_launcher(self):
        import live_view
        L.install("v2", BEST)
        calls = []

        class Real:
            PIPE = subprocess.PIPE

            @staticmethod
            def Popen(args, *a, **k):
                calls.append((args, k))

        shim = L._ViewerSubprocess(Real, live_view.subprocess._viewer_args)
        shim.Popen([sys.executable, str(Path(live_view.__file__).resolve())], stdin=shim.PIPE)
        shim.Popen(["other", "thing"])
        (args, kw), (other, _) = calls
        self.assertEqual(args[:4], [sys.executable, "-m", "sim_training.live_v2", "--viewer-process"])
        self.assertEqual(args[4:], ["v2", *(f"{k}={v}" for k, v in BEST.items())])
        self.assertEqual(kw["cwd"], str(ROOT))
        self.assertEqual(other, ["other", "thing"])

    def test_the_window_process_tints_with_v2(self):
        import live_view
        with patch("live_view.serve") as serve:
            L.viewer_process(["v2", *(f"{k}={v}" for k, v in BEST.items())])
        serve.assert_called_once()
        self.assertEqual(live_view.pole_mask_hsv.params, BEST)

    def test_main_prints_the_masker_and_runs_player_with_the_same_arguments(self):
        argv = ["live", "--model", "rule", "--cbf", "0.10", "--color", "red", "--group", "6", "--camera", "0"]
        for flag, name in (([], "v2"), (["--masker", "v1"], "v1")):
            with self.subTest(masker=name), patch("player.main") as run, redirect_stdout(StringIO()) as out:
                L.main([*flag, *argv])
            run.assert_called_once_with(argv)
            self.assertIn(f"pole masker: {name}", out.getvalue().splitlines()[0])

    def test_recorded_flights_say_which_masker_flew(self):
        from flight_log import FlightLog
        L.install("v2", BEST)
        with tempfile.TemporaryDirectory() as folder:
            log = FlightLog(Path(folder) / "run_01", "rule", 3.05, 110)
            log.__enter__()
            log.pending.put(None)
            log.worker.join()
            info = json.loads((Path(folder) / "run_01" / "masker.json").read_text(encoding="utf-8"))
        self.assertEqual((info["masker"], info["params"]), ("v2", BEST))

    def test_auto_defaults_with_expiry_and_passes_a_fixed_color_to_player(self):
        camera = PreviewCapture([course_frame("red", "blue")] * 42)
        argv = ["live", "--model", "rule", "--cbf", "0.05", "--camera", "2"]
        with patch.object(L, "open_source", return_value=camera) as open_source, \
                patch("player.main") as run, redirect_stdout(StringIO()):
            L.main([*argv, "--tracker-miss-limit", "16"])
        open_source.assert_called_once_with(2, None)
        run.assert_called_once_with([*argv, "--color", "mixed"])
        self.assertTrue(camera.released)

    def test_auto_distinguishes_colors_and_simultaneous_mixed_evidence(self):
        mask = L.make_v2(BEST)
        for colors, expected in ((["blue"], "blue"), (["red"], "red"), (["red", "blue"], "mixed")):
            with self.subTest(colors=colors):
                self.assertEqual(L._choose_color(PreviewCapture([course_frame(*colors)] * 42), mask), expected)
        alternating = [course_frame("blue"), course_frame("red")] * 21
        with self.assertRaisesRegex(ValueError, "unclear pole colors"):
            L._choose_color(PreviewCapture(alternating), mask)

    def test_manual_color_with_expiry_does_not_open_the_preview(self):
        argv = ["live", "--model", "rule", "--cbf", "0.05", "--color", "red"]
        with patch.object(L, "open_source") as open_source, patch("player.main") as run, redirect_stdout(StringIO()):
            L.main([*argv, "--tracker-miss-limit=16", "--tracker-match-radius", "0.10"])
        open_source.assert_not_called()
        run.assert_called_once_with(argv)

    def test_auto_releases_camera_and_stops_before_player_on_static(self):
        static = np.full((480, 640, 3), 75, dtype=np.uint8)
        camera = PreviewCapture([static] * 42)
        with patch.object(L, "open_source", return_value=camera), patch("player.main") as run:
            with self.assertRaisesRegex(SystemExit, "automatic pole color check failed"):
                L.main(["live", "--model", "rule", "--color", "auto"])
        run.assert_not_called()
        self.assertTrue(camera.released)

    def test_expiry_without_cbf_is_rejected_before_camera_selection(self):
        with patch.object(L, "open_source") as open_source, patch("player.main") as run:
            with self.assertRaises(SystemExit):
                L.main(["live", "--model", "rule", "--color", "auto", "--tracker-miss-limit", "16"])
        open_source.assert_not_called()
        run.assert_not_called()

    def test_expiry_settings_are_recorded(self):
        from flight_log import FlightLog

        expiry = {"miss_limit": 16, "match_radius_m": 0.10}
        L.install("v2", BEST, tracker_expiry=expiry)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "run_01"
            log = FlightLog(directory, "rule", 3.05, 110)
            log.__enter__()
            log.pending.put(None)
            log.worker.join()
            info = json.loads((directory / "tracker_expiry.json").read_text(encoding="utf-8"))
            self.assertEqual(info, expiry)

    def test_mixed_mask_preserves_feature_format_and_both_colors(self):
        mask = L.make_v2(BEST)
        crop = course_frame("red", "blue")[110:]
        mixed = mask(crop, "mixed")
        np.testing.assert_array_equal(mixed, mask(crop, "red") | mask(crop, "blue"))
        self.assertEqual(mask_features(mixed).shape, (32,))

    def test_live_expiry_ignores_monochrome_and_logs_expiration(self):
        from pole_flow import build_pole_policy as original
        L.install("v2", BEST, tracker_expiry={"miss_limit": 16, "match_radius_m": 0.10})
        import pole_flow
        policy, _ = pole_flow.build_pole_policy("rule", "plain", .05, "red", "kf")
        self.assertIsInstance(policy.map, VisibleMissPoleTracker)
        self.assertAlmostEqual(policy.cbf.D, .223)
        with self.assertRaisesRegex(SystemExit, "requires --cbf"):
            pole_flow.build_pole_policy("rule")
        with patch("safety_filter.detect", return_value=[(.85, 0.0, {"range": .85, "bearing": 0.0})]):
            for _ in range(2):
                policy.plan_frame(course_frame("red"))
        with patch("safety_filter.detect", return_value=[]):
            for _ in range(15):
                policy.plan_frame(course_frame())
            for _ in range(20):
                policy.plan_frame(np.full((480, 640, 3), 70, dtype=np.uint8))
            self.assertFalse(policy.last["expiry_color_signal"])
            self.assertEqual(len(policy.map.confirmed()), 1)
            for _ in range(15):
                policy.plan_frame(course_frame())
            self.assertEqual(len(policy.map.confirmed()), 1)
            policy.plan_frame(course_frame())
        self.assertEqual(policy.map.confirmed(), [])
        self.assertEqual(policy.last["expired_poles"], [[.85, 0.0]])
        L.uninstall()
        self.assertIs(pole_flow.build_pole_policy, original)


@unittest.skipUnless((ROOT / "sim_training/data/real_v2/trial_100/pole_features.npy").exists() and
                     (ROOT / "il_dataset/trial_45/images").is_dir(), "needs il_dataset and refeatured real_v2")
class RecordedFrameTests(unittest.TestCase):
    """Live features from padded recorded frames equal the v2 training features written by refeature.py."""

    def tearDown(self):
        L.uninstall()

    def test_live_features_equal_training_features(self):
        L.install("v2")
        from rule_policy import RulePolicy
        for trial in (45, 100):                    # blue stored at crop 80, red stored at crop 110
            train = np.load(ROOT / "sim_training/data/real_v2" / f"trial_{trial:02d}" / "pole_features.npy")
            for i in range(0, len(train), max(1, len(train) // 15)):
                frame, color, _ = live_frame(trial, i)
                with self.subTest(trial=trial, frame=i):
                    np.testing.assert_array_equal(RulePolicy(color=color).features(frame), train[i])


if __name__ == "__main__":
    unittest.main()
