"""Random pole layouts and the feasibility check.

    .venv/Scripts/python.exe -m unittest sim_training.tests.test_layouts -v
"""
import unittest

import numpy as np

from sim_training.scene.layouts import COURSE, MOTIFS, SCENE, feasible, random_layout

N_SEEDS = 200
MIN_GAP = 0.15


class TestRandomLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layouts = [random_layout(np.random.default_rng(seed)) for seed in range(N_SEEDS)]

    def test_deterministic(self):
        for seed in (0, 7, 123):
            self.assertEqual(random_layout(np.random.default_rng(seed)), self.layouts[seed])

    def test_motif_names(self):
        for poles, motif in self.layouts:
            self.assertIn(motif, MOTIFS)
            if motif == "empty":
                self.assertEqual(poles, [])

    def test_at_most_8_poles(self):
        counts = [len(p) for p, _ in self.layouts]
        self.assertLessEqual(max(counts), 8)
        self.assertGreater(np.mean(counts), 1.0)          # not degenerate

    def test_centres_inside_course_with_code_margins(self):
        """random_layout keeps x in [x_min - 0.1, x_max + 0.2] and |y| <= y_half (its own filter)."""
        for seed, (poles, _) in enumerate(self.layouts):
            for x, y in poles:
                with self.subTest(seed=seed, pole=(x, y)):
                    self.assertGreaterEqual(x, COURSE["x_min"] - 0.1)
                    self.assertLessEqual(x, COURSE["x_max"] + 0.2)
                    self.assertLessEqual(abs(y), COURSE["y_half"])

    def test_centres_inside_course_box(self):
        """scene.json course box with layouts.py's deliberate margin (x_min - 0.1 .. x_max + 0.2, so patterns
        can start or end just past the nominal box); |y| <= y_half. SPEC's 'x 0.6-2.8 m' is the nominal box."""
        bad = [(seed, (round(x, 3), round(y, 3))) for seed, (poles, _) in enumerate(self.layouts)
               for x, y in poles
               if not (COURSE["x_min"] - 0.1 <= x <= COURSE["x_max"] + 0.2 and abs(y) <= COURSE["y_half"])]
        self.assertEqual(bad, [], f"{len(bad)} pole centres outside x [{COURSE['x_min']}, {COURSE['x_max']}]; "
                                  f"first: {bad[:5]}")

    def test_inside_turf(self):
        lo, hi = COURSE["turf_y"]
        for poles, _ in self.layouts:
            for _, y in poles:
                self.assertTrue(lo < y < hi)

    def test_min_centre_gap(self):
        for seed, (poles, _) in enumerate(self.layouts):
            if len(poles) < 2:
                continue
            p = np.array(poles)
            d = np.linalg.norm(p[:, None] - p[None], axis=-1)[np.triu_indices(len(p), 1)]
            self.assertGreaterEqual(d.min(), MIN_GAP, f"seed {seed}")

    def test_every_layout_feasible(self):
        for seed, (poles, motif) in enumerate(self.layouts):
            self.assertTrue(feasible(poles), f"seed {seed} motif {motif} {poles}")

    def test_motif_variety(self):
        seen = {m for _, m in self.layouts}
        self.assertTrue({"singles", "slalom", "gate", "row"} <= seen, seen)


class TestFeasible(unittest.TestCase):
    def test_empty_course_feasible(self):
        self.assertTrue(feasible([]))

    def test_pole_on_start_infeasible(self):
        self.assertFalse(feasible([(0.0, 0.0)]))

    def test_wall_across_grid_infeasible(self):
        ys = np.arange(-1.6, 1.61, 0.2)
        self.assertFalse(feasible([(1.5, float(y)) for y in ys]))

    def test_wall_with_wide_gap_feasible(self):
        ys = [float(y) for y in np.arange(-1.6, 1.61, 0.2) if abs(y - 0.8) > 0.3]
        self.assertTrue(feasible([(1.5, y) for y in ys]))

    def test_start_enclosed_infeasible(self):
        r = SCENE["pole_radius_m"] + SCENE["guard_radius_m"] + 0.02
        ring = 0.45
        n = int(np.ceil(2 * np.pi * ring / r)) + 2           # neighbours closer than the inflated radius
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        self.assertFalse(feasible([(ring * np.cos(a), ring * np.sin(a)) for a in ang]))


if __name__ == "__main__":
    unittest.main()
