import unittest
from unittest.mock import patch

import numpy as np

from sim_training.scene.close_range_map import (
    fit_stationary_pole,
    observe_cylinder,
    point_from_observation,
)
from sim_training.scene.map_solve import CAM_OFFSET


class CloseRangeMapTests(unittest.TestCase):
    def test_horizontal_tangent_angle_recovers_cylinder_with_unequal_elevations(self):
        radius, distance, bearing = 0.053, 0.32, 0.50
        half_angle = np.arcsin(radius / distance)
        angles = bearing + np.array([-half_angle, half_angle])
        elevation = np.array([-0.32, 0.27])
        edges = np.column_stack([np.cos(elevation) * np.cos(angles),
                                 np.cos(elevation) * np.sin(angles), np.sin(elevation)])
        s = dict(u=200, v=479.5, width=(170.0, 245.0, 200.5), clipped=True)
        with patch("sim_training.scene.close_range_map.ray", side_effect=[np.array([1., 0., 0.]), edges]):
            obs = observe_cylinder(s, [0.0, 0.0, 0.5], np.eye(3), radius=radius)
        expected = CAM_OFFSET[:2] + distance * np.array([np.cos(bearing), np.sin(bearing)])
        np.testing.assert_allclose(point_from_observation(obs), expected)

    def test_fit_waits_for_parallax_and_reduces_consistent_range_bias(self):
        target = np.array([0.9, 0.25])
        origins = np.column_stack([np.linspace(0.0, 0.35, 15), np.linspace(0.0, -0.16, 15)])
        observations = []
        for camera in origins:
            delta = target - camera
            observations.append(dict(cam=camera, bearing=np.arctan2(delta[1], delta[0]),
                                     r=np.linalg.norm(delta) + 0.16))
        self.assertIsNone(fit_stationary_pole(observations[:4]))
        fit = fit_stationary_pole(observations)
        self.assertIsNotNone(fit)
        self.assertLess(np.linalg.norm(fit["p"] - target), 0.025)
