import importlib.util
import unittest
from unittest.mock import Mock, patch

import numpy as np

from landing import DEFAULT_LANDING_DISTANCE_M
from simulation import CONTROL_PERIOD, episode, make_course


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo is required for course physics")
class SimulationTests(unittest.TestCase):
    def fly(self, layout, target, seconds=15):
        import mujoco

        model = make_course(mujoco, layout, target)
        policy = Mock()
        policy.plan_frame.return_value = np.array([[.2, 0, 0, 0]])
        with patch("simulation.camera_frame", return_value=object()):
            result = episode(mujoco, model, None, policy, layout, 0, target, seconds)
        return result, policy.plan_frame.call_count

    def test_distance_handoff_stops_policy_until_touchdown(self):
        target = DEFAULT_LANDING_DISTANCE_M
        result, plans = self.fly("open", target, seconds=25)
        self.assertEqual(result["outcome"], "in_goal")
        self.assertEqual(result["descent_reason"], "distance")
        self.assertGreaterEqual(result["descent_forward_m"], target)
        self.assertLessEqual(result["descent_forward_m"], target + .2 * CONTROL_PERIOD)
        self.assertAlmostEqual(plans * CONTROL_PERIOD, result["descent_at_s"])
        self.assertLess(result["end_xyz_m"][2], .03)

    def test_center_pole_intercepts_straight_flight(self):
        result, _ = self.fly("center", 2.5)
        self.assertEqual(result["outcome"], "collision")
        self.assertEqual(result["contact"], "pole_1")
        self.assertIsNone(result["descent_at_s"])
        self.assertIsNone(result["descent_forward_m"])

    def test_appearance_changes_preserve_obstacle_geometry(self):
        import mujoco

        target = DEFAULT_LANDING_DISTANCE_M
        nominal = make_course(mujoco, "slalom", target)
        pink = make_course(mujoco, "slalom", target, "pink-poles")
        dim = make_course(mujoco, "slalom", target, "dim-room")
        for model in (pink, dim):
            np.testing.assert_array_equal(model.geom_pos, nominal.geom_pos)
            np.testing.assert_array_equal(model.geom_size, nominal.geom_size)
        self.assertGreater(pink.geom("pole_1").rgba[0], nominal.geom("pole_1").rgba[0])
        np.testing.assert_array_equal(dim.geom_rgba, nominal.geom_rgba)
        self.assertTrue(np.all(dim.vis.headlight.diffuse < nominal.vis.headlight.diffuse))

    def test_timeout_lands_without_counting_a_success(self):
        result, _ = self.fly("open", 2.5, seconds=.15)
        self.assertEqual(result["outcome"], "timeout")
        self.assertEqual(result["descent_reason"], "timeout")
        self.assertLess(result["end_xyz_m"][2], .03)
