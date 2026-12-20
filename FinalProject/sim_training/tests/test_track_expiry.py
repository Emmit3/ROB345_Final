import unittest
from unittest.mock import patch

import numpy as np

from sim_training.eval.track_expiry import VisibleMissPoleTracker


class VisibleMissTests(unittest.TestCase):
    def setUp(self):
        self.tracker = VisibleMissPoleTracker(8, 0.10)
        self.mask = np.zeros((32, 32), dtype=np.uint8)
        self.sighting(0.85)
        self.sighting(0.85)
        self.track, = self.tracker.confirmed()

    def sighting(self, distance):
        detection = (distance, 0.0, {"range": distance, "bearing": 0.0})
        with patch("safety_filter.detect", return_value=[detection]):
            self.tracker.update(self.mask, 0.0, 0.0)

    def miss(self, count=1, yaw=0.0, mask=None):
        for _ in range(count):
            self.tracker.update(self.mask if mask is None else mask, 0.0, 0.0, yaw)

    def test_eighth_visible_miss_removes_track_and_reacquisition_starts_fresh(self):
        self.miss(7)
        self.assertEqual(len(self.tracker.confirmed()), 1)
        self.miss()
        self.assertEqual(self.tracker.confirmed(), [])
        self.assertEqual(self.tracker.expired_positions, [[0.85, 0.0]])
        self.sighting(0.85)
        self.assertEqual(self.tracker.confirmed(), [])
        self.sighting(0.85)
        self.assertEqual(len(self.tracker.confirmed()), 1)

    def test_sighting_in_match_radius_restarts_count_even_if_not_associated(self):
        self.miss(7)
        self.tracker.gate_chi2 = self.tracker.merge_chi2 = 0.0
        self.sighting(0.94)
        self.assertEqual(self.track["hits"], 2)
        self.miss(7)
        self.assertEqual(len(self.tracker.confirmed()), 1)
        self.miss()
        self.assertEqual(self.tracker.confirmed(), [])

    def test_sighting_outside_match_radius_does_not_support_unassociated_track(self):
        self.miss(7)
        self.tracker.gate_chi2 = self.tracker.merge_chi2 = 0.0
        self.sighting(0.96)
        self.assertEqual(self.tracker.confirmed(), [])

    def test_occluding_sighting_protects_far_track(self):
        self.miss(7)
        for _ in range(12):
            self.sighting(0.40)
        self.assertEqual(len(self.tracker.confirmed()), 2)
        self.assertEqual(self.track["visible_misses"], 0)

    def test_off_camera_and_corrupt_frames_break_miss_streak(self):
        saturated = np.ones_like(self.mask)
        self.miss(7)
        self.miss(10, mask=saturated)
        self.assertEqual(len(self.tracker.confirmed()), 1)
        self.miss(7)
        self.miss(10, yaw=np.pi / 2)
        self.assertEqual(len(self.tracker.confirmed()), 1)
        self.miss(7)
        self.assertEqual(len(self.tracker.confirmed()), 1)
        self.miss()
        self.assertEqual(self.tracker.confirmed(), [])

    def test_range_uncertainty_preserves_track_near_view_boundary(self):
        self.track["P"] = np.diag([0.2**2, 0.04**2])
        for _ in range(12):
            self.tracker.update(self.mask, 0.57, 0.0)
        self.assertEqual(len(self.tracker.confirmed()), 1)
        self.assertEqual(self.track["visible_misses"], 0)
