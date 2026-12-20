"""Geometry pole masks (sim_training/scene/pole_camera.py).

Conventions (sim_calibration.py): body frame x forward, y left, z up; image column grows to the right,
so a pole on the left (+y) appears left of centre; positive yaw turns the nose left (rot_z), so a
world-fixed pole straight ahead moves to the right in the image.

    .venv/Scripts/python.exe -m unittest sim_training.tests.test_pole_camera -v
"""
import math
import unittest

import numpy as np

from pole_features import BINS
from sim_training.scene.pole_camera import CROP_TOP, FRAME_H, FRAME_W, PoleCamera

POS = (0.0, 0.0, 0.55)


def col_centre_px(mask, step):
    cols = np.nonzero(mask.any(0))[0]
    return cols.mean() * step + 0.5


def low_row_px(mask, step):
    rows = np.nonzero(mask.any(1))[0]
    return CROP_TOP + rows.max() * step + step / 2       # PoleCamera samples each block at its centre


class TestPoleCamera(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cam = PoleCamera(step=4)
        cls.step = cls.cam.step
        import json
        from sim_training.scene.pole_camera import ROOT
        cls.cal = json.loads((ROOT / "sim_calibration" / "calibration.json").read_text(encoding="utf-8"))["camera"]

    def setUp(self):
        self.cam.guard = np.zeros(self.cam.shape, bool)       # no prop guards unless a test asks

    def test_grid_shape(self):
        self.assertEqual(self.cam.shape, (len(range(CROP_TOP, FRAME_H, 4)), len(range(0, FRAME_W, 4))))

    def test_pole_straight_ahead_in_centre(self):
        for x in (0.6, 1.0, 1.5, 2.5):
            with self.subTest(x=x):
                m = self.cam.mask(POS, [(x, 0.0)])
                self.assertTrue(m.any())
                self.assertAlmostEqual(col_centre_px(m, self.step), FRAME_W / 2, delta=6)
                f = self.cam.features(m)
                occupied = np.nonzero(f[:BINS] > 0)[0]
                self.assertTrue(set(occupied) <= {6, 7, 8, 9}, occupied)
                if x <= 2.0:   # a far thin pole centred on the 7|8 boundary splits below MIN_COVERAGE (real masks too)
                    self.assertTrue({7, 8} & set(occupied))

    def test_base_row_matches_analytic_fisheye(self):
        sc = self.cam.scene
        cam_off = np.array(sc["camera_offset_m"])
        f, k1, cy, tilt = self.cal["f"], self.cal["k1"], self.cal["cy"], math.radians(self.cal["mount_tilt_deg"])
        for x in (1.0, 1.5, 2.0, 2.5):
            with self.subTest(x=x):
                dist = x - sc["pole_radius_m"] - cam_off[0]
                drop = POS[2] + cam_off[2] - sc["blue_bottom_m"]
                theta = math.atan2(drop, dist) - tilt                       # below the optical axis
                v_expected = cy + f * (theta + k1 * theta ** 3)
                m = self.cam.mask(POS, [(x, 0.0)])
                self.assertAlmostEqual(low_row_px(m, self.step), v_expected, delta=self.step + 1)

    def test_nearer_pole_lower_base_more_coverage(self):
        fs = {x: self.cam.features(self.cam.mask(POS, [(x, 0.0)])) for x in (0.8, 1.2, 1.8, 2.6)}
        xs = sorted(fs)
        for near, far in zip(xs, xs[1:]):
            with self.subTest(near=near, far=far):
                self.assertGreater(fs[near][BINS:].max(), fs[far][BINS:].max())
                self.assertGreater(fs[near][:BINS].sum(), fs[far][:BINS].sum())
                mn, mf = self.cam.mask(POS, [(near, 0.0)]), self.cam.mask(POS, [(far, 0.0)])
                self.assertGreater(low_row_px(mn, self.step), low_row_px(mf, self.step))
                self.assertGreater(mn.sum(), mf.sum())

    def test_mask_is_or_of_pole_masks(self):
        rng = np.random.default_rng(0)
        for trial in range(25):
            self.cam.new_episode(rng)                                       # random real guard template
            poles = [(float(rng.uniform(0.3, 3.0)), float(rng.uniform(-1.0, 1.0))) for _ in range(rng.integers(1, 7))]
            pos = (float(rng.uniform(-0.2, 0.5)), float(rng.uniform(-0.3, 0.3)), float(rng.uniform(0.5, 0.6)))
            att = dict(yaw_deg=float(rng.uniform(-15, 15)), nose_down_deg=float(rng.uniform(-5, 5)),
                       left_down_deg=float(rng.uniform(-5, 5)))
            with self.subTest(trial=trial):
                parts = self.cam.pole_masks(pos, poles, **att)
                union = np.zeros(self.cam.shape, bool)
                for p in parts:
                    self.assertEqual(p.shape, self.cam.shape)
                    self.assertTrue(p.any())                              # only visible poles are returned
                    union |= p
                np.testing.assert_array_equal(self.cam.mask(pos, poles, **att), union)

    def test_pole_behind_invisible(self):
        behind = [(-1.0, 0.0), (-0.3, 0.5), (-0.2, -0.6), (-2.0, 1.0), (0.0, 1.0), (0.0, -1.0)]
        self.assertEqual(self.cam.pole_masks(POS, behind), [])
        self.assertFalse(self.cam.mask(POS, behind).any())
        np.testing.assert_array_equal(self.cam.features(self.cam.mask(POS, behind)), 0.0)
        # a visible pole is unaffected by poles behind
        front = self.cam.mask(POS, [(1.5, 0.0)])
        np.testing.assert_array_equal(self.cam.mask(POS, behind + [(1.5, 0.0)]), front)

    def test_pole_on_left_appears_left(self):
        c0 = col_centre_px(self.cam.mask(POS, [(1.5, 0.0)]), self.step)
        cl = col_centre_px(self.cam.mask(POS, [(1.5, 0.4)]), self.step)
        cr = col_centre_px(self.cam.mask(POS, [(1.5, -0.4)]), self.step)
        self.assertLess(cl, c0 - 30)
        self.assertGreater(cr, c0 + 30)

    def test_yaw_shifts_pole_sideways(self):
        cols = {yaw: col_centre_px(self.cam.mask(POS, [(1.5, 0.0)], yaw_deg=yaw), self.step)
                for yaw in (-20, -10, 0, 10, 20)}
        # yaw left (+) -> the pole moves right in the image, monotonically
        self.assertTrue(all(cols[a] < cols[b] for a, b in ((-20, -10), (-10, 0), (0, 10), (10, 20))), cols)
        self.assertAlmostEqual(cols[10] - cols[0], cols[0] - cols[-10], delta=6)   # symmetric
        # turning the nose toward a pole on the left brings it back to the centre
        y = 0.4
        yaw = math.degrees(math.atan2(y, 1.5))
        self.assertAlmostEqual(col_centre_px(self.cam.mask(POS, [(1.5, y)], yaw_deg=yaw), self.step),
                               FRAME_W / 2, delta=8)

    def test_nose_down_raises_base(self):
        rows = {nd: low_row_px(self.cam.mask(POS, [(1.5, 0.0)], nose_down_deg=nd), self.step) for nd in (-10, 0, 10)}
        self.assertGreater(rows[-10], rows[0])
        self.assertGreater(rows[0], rows[10])

    def _check_mirror(self, cam):
        from pole_features import mirror
        for x, y in ((1.0, 0.3), (1.6, 0.5), (2.2, -0.2)):
            with self.subTest(step=cam.step, x=x, y=y):
                f = cam.features(cam.mask(POS, [(x, y)]))
                g = cam.features(cam.mask(POS, [(x, -y)]))
                np.testing.assert_allclose(mirror(f), g, atol=0.03)
                np.testing.assert_array_equal(mirror(f)[:BINS] > 0, g[:BINS] > 0)

    def test_mirrored_poles_give_mirrored_features(self):
        """SPEC: mirrored poles give mirrored features (on the default step-4 grid used by env/generate)."""
        self._check_mirror(self.cam)

    def test_mirrored_poles_give_mirrored_features_step1(self):
        """Control: on the full-resolution grid the projection is mirror-symmetric."""
        self._check_mirror(PoleCamera(step=1))

    def test_guard_pixels_never_pole(self):
        rng = np.random.default_rng(1)
        hits = 0
        for _ in range(20):
            self.cam.new_episode(rng)
            guard = self.cam.guard.copy()
            self.assertEqual(guard.shape, self.cam.shape)
            for poles in ([(0.35, 0.2)], [(0.35, -0.2)], [(0.4, 0.0), (0.8, 0.45), (0.8, -0.45)]):
                m = self.cam.mask(POS, poles)
                self.assertFalse((m & guard).any())
                self.cam.guard = np.zeros(self.cam.shape, bool)
                hits += int((self.cam.mask(POS, poles) & guard).any())    # guard really hides something
                self.cam.guard = guard
        self.assertGreater(hits, 0)


if __name__ == "__main__":
    unittest.main()
