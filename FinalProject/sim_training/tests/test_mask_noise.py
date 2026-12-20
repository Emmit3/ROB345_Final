"""Mask degradation (sim_training/scene/mask_noise.py).

    .venv/Scripts/python.exe -m unittest sim_training.tests.test_mask_noise -v
"""
import unittest

import numpy as np

from sim_training.scene.mask_noise import DEFAULT, degrade, load

H, W, STEP = 93, 160, 4
OFF = dict(edge_px=(0.0, 0.0), glare_p=0.0, glare_frac=(0.0, 0.0), miss_p=0.0, false_p=0.0, gap_p=0.0)


def bar(c0, c1, r0=0, r1=H):
    m = np.zeros((H, W), bool)
    m[r0:r1, c0:c1] = True
    return m


def poles_scene():
    """Three poles: a near one reaching the top of the image, two farther ones."""
    return [bar(70, 84, 0, 90), bar(20, 26, 15, 60), bar(120, 124, 25, 50)]


def union(ms):
    out = np.zeros((H, W), bool)
    for m in ms:
        out |= m
    return out


def widths(m):
    """Mask width per row (rows with any pixel)."""
    w = m.sum(1)
    return w[w > 0]


class TestDegrade(unittest.TestCase):
    def test_load_defaults(self):
        p = load("does/not/exist.json")
        self.assertEqual(p, DEFAULT)
        self.assertIsNot(p, DEFAULT)

    def test_no_masks_returns_none(self):
        self.assertIsNone(degrade([], np.random.default_rng(0), STEP, DEFAULT))

    def test_all_off_equals_union(self):
        ms = poles_scene()
        for seed in range(20):
            out = degrade(ms, np.random.default_rng(seed), STEP, OFF)
            self.assertEqual(out.dtype, bool)
            np.testing.assert_array_equal(out, union(ms))

    def test_inputs_not_modified(self):
        ms = poles_scene()
        before = [m.copy() for m in ms]
        p = dict(DEFAULT, edge_px=(4.0, 8.0), glare_p=1.0, glare_frac=(0.3, 0.6), false_p=1.0, gap_p=1.0)
        for seed in range(20):
            degrade(ms, np.random.default_rng(seed), STEP, p)
        for a, b in zip(before, ms):
            np.testing.assert_array_equal(a, b)

    def test_miss_p_one_gives_empty(self):
        ms = poles_scene()
        for seed in range(20):
            out = degrade(ms, np.random.default_rng(seed), STEP, dict(OFF, miss_p=1.0))
            self.assertIsNotNone(out)
            self.assertEqual(out.shape, (H, W))
            self.assertFalse(out.any())

    def test_edge_erosion_removes_only_and_narrows(self):
        ms = [bar(70, 84, 10, 90)]                                    # 14 cells wide
        for edge_px in (4.0, 8.0, 12.0):
            k = int(edge_px / STEP)
            out = degrade(ms, np.random.default_rng(0), STEP, dict(OFF, edge_px=(edge_px, edge_px)))
            with self.subTest(edge_px=edge_px):
                self.assertFalse((out & ~ms[0]).any())                 # never adds pixels
                np.testing.assert_array_equal(widths(out), 14 - 2 * k)  # k cells off each side
                np.testing.assert_array_equal(out.any(1), ms[0].any(1))  # same rows (vertical extent kept)

    def test_fractional_edge_erodes_zero_or_one_cell(self):
        ms = [bar(70, 84, 10, 90)]
        seen = set()
        for seed in range(200):
            out = degrade(ms, np.random.default_rng(seed), STEP, dict(OFF, edge_px=(2.0, 2.0)))   # 0.5 cell
            self.assertFalse((out & ~ms[0]).any())
            seen.add(int(widths(out)[0]))
        self.assertEqual(seen, {12, 14})

    def test_edge_erosion_removes_thin_poles(self):
        ms = [bar(120, 122, 25, 50)]                                  # 2 cells wide
        out = degrade(ms, np.random.default_rng(0), STEP, dict(OFF, edge_px=(8.0, 8.0)))
        self.assertFalse(out.any())

    def test_glare_cuts_top_of_near_poles_only(self):
        near, far = bar(70, 84, 0, 90), bar(20, 26, 15, 60)
        p = dict(OFF, glare_p=1.0, glare_frac=(0.5, 0.5))
        out = degrade([near, far], np.random.default_rng(0), STEP, p)
        self.assertFalse((out & ~union([near, far])).any())
        np.testing.assert_array_equal(out[:, 20:26], far[:, 20:26])      # far pole untouched
        rows = np.nonzero(out[:, 70:84].any(1))[0]
        self.assertEqual(rows.min(), 45)                                 # top half of 90 rows cut
        self.assertEqual(rows.max(), 89)

    def test_subset_of_union_without_false_blobs(self):
        ms = poles_scene()
        u = union(ms)
        rng_p = np.random.default_rng(123)
        for seed in range(300):
            p = dict(edge_px=(0.0, float(rng_p.uniform(0, 12))), glare_p=float(rng_p.uniform()),
                     glare_frac=(0.0, float(rng_p.uniform(0, 0.9))), miss_p=float(rng_p.uniform(0, 0.5)),
                     false_p=0.0, gap_p=float(rng_p.uniform()))
            out = degrade(ms, np.random.default_rng(seed), STEP, p)
            self.assertFalse((out & ~u).any(), f"seed {seed} params {p}")

    def test_false_blob_is_one_thin_tall_bar(self):
        ms = poles_scene()
        u = union(ms)
        for seed in range(100):
            out = degrade(ms, np.random.default_rng(seed), STEP, dict(OFF, false_p=1.0))
            with self.subTest(seed=seed):
                self.assertFalse((u & ~out).any())                        # nothing of the poles lost
                extra = out & ~u
                cols = np.nonzero(extra.any(0))[0]
                rows = np.nonzero(extra.any(1))[0]
                if len(cols) == 0:
                    continue                                              # blob fell entirely on a pole
                self.assertLessEqual(cols.max() - cols.min() + 1, max(1, int(10 / STEP)))
                self.assertLessEqual(rows.max() - rows.min() + 1, int(0.6 * H))

    def test_false_blob_on_empty_frame(self):
        """A false blob can appear even when every pole is missed."""
        ms = poles_scene()
        out = degrade(ms, np.random.default_rng(0), STEP, dict(OFF, miss_p=1.0, false_p=1.0))
        self.assertTrue(out.any())
        self.assertGreaterEqual(out.sum(0).max(), int(0.2 * H))

    def test_gap_removes_a_horizontal_band(self):
        ms = poles_scene()
        u = union(ms)
        for seed in range(50):
            out = degrade(ms, np.random.default_rng(seed), STEP, dict(OFF, gap_p=1.0))
            lost = u & ~out
            self.assertFalse((out & ~u).any())
            rows = np.nonzero(lost.any(1))[0]
            if len(rows):
                self.assertLessEqual(rows.max() - rows.min() + 1, int(16 / STEP))
                # the band is full width: every pole pixel in those rows is gone
                self.assertFalse(out[rows.min():rows.max() + 1].any())

    def test_base_raise_drops_bottom_rows_only(self):
        ms = poles_scene()
        out = degrade(ms, np.random.default_rng(0), STEP, dict(OFF, base_raise_px=(8.0, 8.0)))   # 2 cells
        self.assertFalse((out & ~union(ms)).any())
        for m in ms:
            rows = np.nonzero(m.any(1))[0]
            cols = np.nonzero(m.any(0))[0]
            sub = out[:, cols.min():cols.max() + 1]
            got = np.nonzero(sub.any(1))[0]
            self.assertEqual(got.max(), rows.max() - 2)
            self.assertEqual(got.min(), rows.min())

    def test_base_lower_extends_bottom_row_down(self):
        """Negative base_raise_px lowers the base: the only pixels added are copies of each pole's bottom
        row directly below it (this is the one intended exception to 'subset of the union')."""
        ms = poles_scene()
        u = union(ms)
        out = degrade(ms, np.random.default_rng(0), STEP, dict(OFF, base_raise_px=(-8.0, -8.0)))
        self.assertFalse((u & ~out).any())
        expected = u.copy()
        for m in ms:
            b = np.nonzero(m.any(1))[0].max()
            expected[b + 1:b + 3] |= m[b]
        np.testing.assert_array_equal(out, expected)

    def test_subset_of_union_with_base_raise(self):
        ms = poles_scene()
        u = union(ms)
        rng_p = np.random.default_rng(7)
        for seed in range(200):
            p = dict(OFF, edge_px=(0.0, float(rng_p.uniform(0, 8))), miss_p=0.1, glare_p=0.5,
                     glare_frac=(0.0, 0.5), gap_p=0.3, base_raise_px=(0.0, float(rng_p.uniform(0, 30))))
            out = degrade(ms, np.random.default_rng(seed), STEP, p)
            self.assertFalse((out & ~u).any(), f"seed {seed} params {p}")

    def test_false_blob_width_param(self):
        ms = [bar(70, 84, 0, 90)]
        u = union(ms)
        for seed in range(50):
            out = degrade(ms, np.random.default_rng(seed), STEP, dict(OFF, false_p=1.0, false_w_px=(16.0, 16.0)))
            extra = out & ~u
            cols = np.nonzero(extra.any(0))[0]
            if len(cols):
                self.assertLessEqual(cols.max() - cols.min() + 1, 4)

    def test_default_params_deterministic(self):
        ms = poles_scene()
        a = degrade(ms, np.random.default_rng(42), STEP, DEFAULT)
        b = degrade(ms, np.random.default_rng(42), STEP, DEFAULT)
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
