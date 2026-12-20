"""Re-featuring real trials to the live crop (sim_training/scene/refeature.py `one`).

Builds tiny synthetic trials in a temp dir; il_dataset is never touched.

    .venv/Scripts/python.exe -m unittest sim_training.tests.test_refeature -v
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from augmentation.augment import pole_mask_hsv
from pole_features import BINS, FEATURES, mask_features
from sim_training.scene.refeature import LIVE_CROP, masker_fn, one

BLUE_BGR = (255, 40, 0)          # saturated blue (H ~110, S 255, V 255)
BG_BGR = (60, 110, 40)           # turf-ish green
BAR_COLS = (300, 340)            # strip 7..8 (640 / 16 = 40 px strips)
BLOB_COLS = (40, 80)             # exactly strip 1
BLOB_ROWS = 30                   # the blob lives only in the top 30 rows


def make_image(h):
    img = np.zeros((h, 640, 3), np.uint8)
    img[:] = BG_BGR
    img[BLOB_ROWS:, BAR_COLS[0]:BAR_COLS[1]] = BLUE_BGR       # pole bar below the blob rows
    img[:BLOB_ROWS, BLOB_COLS[0]:BLOB_COLS[1]] = BLUE_BGR      # blob in the top 30 rows only
    return img


def make_trial(root, name, crop_top=80, color="blue", h=400, n=2, with_features=False):
    d = Path(root) / name
    (d / "images").mkdir(parents=True)
    (d / "masks").mkdir()
    log = []
    for i in range(n):
        p = f"images/frame_{i:06d}.jpg"
        cv2.imwrite(str(d / p), make_image(h), [cv2.IMWRITE_JPEG_QUALITY, 95])
        log.append(dict(timestep=i, timestamp=0.05 * i, image_path=p,
                        state=dict(x=0.0, y=0.0, z=0.55, vx=0.0, vy=0.0, vz=0.0, roll=0.0, pitch=0.0, yaw=0.0),
                        action=[0.2, 0.0, 0.0, 0.0]))
    (d / "data_log.json").write_text(json.dumps(log), encoding="utf-8")
    (d / "metadata.json").write_text(json.dumps(dict(crop_top=crop_top, trial_number=1)), encoding="utf-8")
    (d / "masks" / "pole_color.txt").write_text(color, encoding="utf-8")
    if with_features:
        rng = np.random.default_rng(0)
        np.save(d / "pole_features.npy", rng.random((n, FEATURES)).astype(np.float32))
    return d


class TestRefeature(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="refeature_test_"))
        self.src = self.tmp / "src"
        self.dst = self.tmp / "dst"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_one(self, d, masker="v1"):
        out = self.dst / d.name
        name, what, missing = one((str(d), str(out), masker))
        self.assertEqual(name, d.name)
        return out, what, missing

    def test_crop80_drops_30_extra_rows(self):
        for masker in ("v1", "v2"):
            with self.subTest(masker=masker):
                d = make_trial(self.src / masker, "trial_45", crop_top=80, h=400)
                out, what, missing = self.run_one(d, masker)
                self.assertEqual(missing, 0)
                self.assertIn("crop 80->110", what)
                f = np.load(out / "pole_features.npy")
                self.assertEqual(f.shape, (2, FEATURES))
                self.assertEqual(f.dtype, np.float32)
                fn, _ = masker_fn(masker)
                img = cv2.imread(str(d / "images" / "frame_000000.jpg"))
                expected = mask_features(fn(img[LIVE_CROP - 80:], "blue"))
                uncropped = mask_features(fn(img, "blue"))
                np.testing.assert_array_equal(f[0], expected)
                np.testing.assert_array_equal(f[1], expected)
                # the blob in the top 30 rows is ignored; the pole bar is kept
                self.assertEqual(f[0][1], 0.0)
                self.assertEqual(f[0][BINS + 1], 0.0)
                self.assertGreater(uncropped[1], 0.0, "test setup: the blob would count without the crop")
                self.assertTrue((f[0][7:9] > 0).all())
                self.assertAlmostEqual(float(f[0][BINS + 7]), 1.0, places=6)   # bar reaches the bottom row
                meta = json.loads((out / "metadata.json").read_text())
                self.assertEqual(meta["crop_top"], LIVE_CROP)
                self.assertEqual(meta["refeature"]["from_crop"], 80)
                self.assertEqual((out / "data_log.json").read_bytes(), (d / "data_log.json").read_bytes())

    def test_crop110_not_cropped(self):
        d = make_trial(self.src, "trial_100", crop_top=110, h=370)
        out, what, _ = self.run_one(d, "v1")
        self.assertIn("crop 110->110", what)
        f = np.load(out / "pole_features.npy")
        img = cv2.imread(str(d / "images" / "frame_000000.jpg"))
        np.testing.assert_array_equal(f[0], mask_features(pole_mask_hsv(img, "blue")))
        self.assertGreater(f[0][1], 0.0, "blob rows of a crop-110 image must be kept")

    def test_missing_metadata_defaults_to_live_crop(self):
        d = make_trial(self.src, "trial_101", crop_top=110, h=370)
        (d / "metadata.json").unlink()
        out, _, _ = self.run_one(d, "v1")
        f = np.load(out / "pole_features.npy")
        self.assertGreater(f[0][1], 0.0)

    def test_missing_image_counted_and_zero(self):
        d = make_trial(self.src, "trial_46", crop_top=80, h=400)
        (d / "images" / "frame_000001.jpg").unlink()
        level = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)     # expected "can't open" warning
        try:
            out, _, missing = self.run_one(d, "v1")
        finally:
            cv2.utils.logging.setLogLevel(level)
        self.assertEqual(missing, 1)
        f = np.load(out / "pole_features.npy")
        np.testing.assert_array_equal(f[1], 0.0)
        self.assertTrue(f[0].any())

    def test_shared_trial_keeps_features_byte_for_byte(self):
        d = make_trial(self.src, "trial_255_shared", crop_top=80, h=400, with_features=True)
        out, what, _ = self.run_one(d, "v2")
        self.assertEqual(what, "kept")
        self.assertEqual((out / "pole_features.npy").read_bytes(), (d / "pole_features.npy").read_bytes())
        meta = json.loads((out / "metadata.json").read_text())
        self.assertEqual(meta["crop_top"], 80)                  # untouched trial keeps its crop
        self.assertIn("refeature", meta)

    def test_mixed_colour_trial_keeps_features_byte_for_byte(self):
        for color in ("mixed", "pink"):
            with self.subTest(color=color):
                d = make_trial(self.src / color, "trial_30", crop_top=80, h=400, color=color, with_features=True)
                out = self.dst / color / d.name
                _, what, _ = one((str(d), str(out), "v1"))
                self.assertEqual(what, "kept")
                self.assertEqual((out / "pole_features.npy").read_bytes(),
                                 (d / "pole_features.npy").read_bytes())

    def test_source_trial_never_written(self):
        d = make_trial(self.src, "trial_47", crop_top=80, h=400, with_features=True)
        before = {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}
        self.run_one(d, "v2")
        after = {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
