"""Pole masker v2 (hysteresis growth from the live HSV mask).

    .venv/Scripts/python.exe -m unittest sim_training.tests.test_masker -v
"""
import unittest

import cv2
import numpy as np

from augmentation.augment import POLE_COLORS, pole_mask_hsv
from sim_training.scene.masker import DEFAULT, pole_mask_v2, weak_ranges

BG_HSV = (48, 150, 90)          # turf green
STRONG = (110, 220, 200)        # saturated blue, inside the live range (S >= 80, V >= 40)
FAINT_S = (110, 62, 200)        # blue hue, saturation below the live threshold but above 80 - s_drop
FAINT_V = (110, 200, 28)        # blue hue, shaded: V below 40 but above 40 - v_drop
# s_drop / v_drop used in these tests (the defaults); faint pixels must fall between both thresholds
KW = dict(s_drop=35, v_drop=30, hue_widen=6, grow_iters=0)


def hsv_image(h=200, w=320, bg=BG_HSV):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = bg
    return img


def to_bgr(hsv):
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class TestMaskerV2(unittest.TestCase):
    def test_faint_colours_are_weak_not_strong(self):
        """Sanity check of the synthetic colours after the HSV->BGR->HSV round trip."""
        for colour, want_strong in ((STRONG, True), (FAINT_S, False), (FAINT_V, False)):
            px = cv2.cvtColor(to_bgr(np.full((8, 8, 3), colour, np.uint8)), cv2.COLOR_BGR2HSV)
            (lo, hi), = POLE_COLORS["blue"]
            strong = cv2.inRange(px, np.array(lo), np.array(hi)).all()
            (wlo, whi), = weak_ranges("blue", KW["s_drop"], KW["v_drop"], KW["hue_widen"])
            weak = cv2.inRange(px, np.array(wlo), np.array(whi)).all()
            self.assertEqual(bool(strong), want_strong, colour)
            self.assertTrue(weak, colour)

    def scene(self):
        hsv = hsv_image()
        hsv[20:180, 140:160] = STRONG              # strong pole body
        hsv[20:180, 134:140] = FAINT_S             # faint left edge touching it
        hsv[20:180, 160:166] = FAINT_V             # shaded right edge touching it
        hsv[0:20, 140:160] = FAINT_S               # glare-washed top touching it
        hsv[60:140, 30:42] = FAINT_S               # isolated faint blob, far from any strong pixel
        hsv[60:140, 260:272] = FAINT_V             # isolated shaded blob
        return to_bgr(hsv)

    def test_superset_of_live_mask(self):
        img = self.scene()
        v1 = pole_mask_hsv(img, "blue") > 0
        for kw in (KW, DEFAULT, dict(s_drop=20, v_drop=40, hue_widen=6, grow_iters=0),
                   dict(s_drop=35, v_drop=30, hue_widen=6, grow_iters=2)):
            with self.subTest(kw=kw):
                v2 = pole_mask_v2(img, "blue", **kw) > 0
                self.assertTrue(v1.any())
                self.assertFalse((v1 & ~v2).any())

    def test_superset_on_noisy_image(self):
        rng = np.random.default_rng(0)
        hsv = hsv_image()
        hsv[..., 0] = rng.integers(80, 140, hsv.shape[:2])
        hsv[..., 1] = rng.integers(0, 256, hsv.shape[:2])
        hsv[..., 2] = rng.integers(0, 256, hsv.shape[:2])
        hsv[30:170, 100:130] = STRONG
        img = to_bgr(hsv.astype(np.uint8))
        v1 = pole_mask_hsv(img, "blue") > 0
        v2 = pole_mask_v2(img, "blue", **KW) > 0
        self.assertTrue(v1.any())
        self.assertFalse((v1 & ~v2).any())

    def test_faint_edge_touching_strong_recovered(self):
        img = self.scene()
        v1 = pole_mask_hsv(img, "blue") > 0
        v2 = pole_mask_v2(img, "blue", **KW) > 0
        for name, sl in (("faint-saturation edge", np.s_[25:175, 135:139]),
                         ("shaded edge", np.s_[25:175, 161:165]),
                         ("glare top", np.s_[2:18, 142:158])):
            with self.subTest(region=name):
                self.assertFalse(v1[sl].any(), "the live mask should miss it")
                self.assertTrue(v2[sl].all(), "v2 should recover it")

    def test_isolated_faint_blob_rejected(self):
        img = self.scene()
        v2 = pole_mask_v2(img, "blue", **KW) > 0
        self.assertFalse(v2[55:145, 25:47].any())
        self.assertFalse(v2[55:145, 255:277].any())

    def test_no_strong_pixels_gives_empty(self):
        hsv = hsv_image()
        hsv[20:180, 140:160] = FAINT_S
        out = pole_mask_v2(to_bgr(hsv), "blue", **KW)
        self.assertEqual(out.dtype, np.uint8)
        self.assertFalse(out.any())

    def test_output_format(self):
        out = pole_mask_v2(self.scene(), "blue", **KW)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, (200, 320))
        self.assertTrue(set(np.unique(out)) <= {0, 255})

    def test_red_hue_wrap(self):
        hsv = hsv_image()
        hsv[20:180, 140:160] = (175, 200, 180)       # strong red (upper hue band)
        hsv[20:180, 160:166] = (3, 45, 180)          # faint red across the wrap, low saturation
        hsv[60:140, 30:42] = (3, 45, 180)            # isolated faint red
        img = to_bgr(hsv)
        v1 = pole_mask_hsv(img, "red") > 0
        v2 = pole_mask_v2(img, "red", **KW) > 0
        self.assertFalse((v1 & ~v2).any())
        self.assertFalse(v1[25:175, 161:165].any())
        self.assertTrue(v2[25:175, 161:165].all())
        self.assertFalse(v2[55:145, 25:47].any())


if __name__ == "__main__":
    unittest.main()
