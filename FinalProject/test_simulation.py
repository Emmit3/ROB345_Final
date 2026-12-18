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
        self.assertAlmostEqual(plans * CONTROL_PERIOD, result["descent_at_s"], delta=6e-4)  # stored to 1 ms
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


def synthetic_calibration():
    color = dict(bgr_median=[120., 120., 120.], bgr_std=[1., 1., 1.])
    axis = dict(gain=.5, tau_s=.1, delay_steps=3, rmse_mps=0., residual_std_mps=0.)
    guard = np.zeros((480, 640, 4), np.uint8)
    guard[400:, :, 3] = 255
    return dict(
        dynamics=dict(forward=axis, lateral=dict(axis)),
        attitude=dict(nose_down_deg_per_mps2=4., left_down_deg_per_mps2=4.),
        latency=dict(image_lag_steps=1),
        colors={k: color for k in ("turf", "white", "end_wall", "pole")},
        noise=dict(pixel_std=0.),
        camera=dict(f=230., k1=0., cy=240., mount_tilt_deg=2., turf_half_width=1.6, turf_center_y=0.,
                    end_wall_x=4., z_offset=0., end_panel_half_width=1.),
        guard_images=[guard],
    )


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo is required for course physics")
class CalibratedSimulationTests(unittest.TestCase):
    def test_calibrated_course_keeps_obstacles_and_moves_the_room(self):
        import mujoco

        nominal = make_course(mujoco, "slalom", 3.05)
        calibrated = make_course(mujoco, "slalom", 3.05, realism="calibrated", calibration=synthetic_calibration(),
                                 render_size=(64, 64))
        for i in (1, 2, 3):
            np.testing.assert_array_equal(calibrated.geom(f"pole_{i}").pos, nominal.geom(f"pole_{i}").pos)
            np.testing.assert_array_equal(calibrated.geom(f"pole_{i}").size, nominal.geom(f"pole_{i}").size)
        self.assertAlmostEqual(calibrated.geom("end_wall").pos[0], 4.)
        self.assertAlmostEqual(calibrated.geom("left_wall").pos[1], 1.63)
        self.assertEqual(calibrated.ncam, 5)

    def test_flight_delays_and_scales_commands(self):
        from simulation import RealFlight
        from sim_calibration import CalibratedCamera

        cal = synthetic_calibration()
        flight = RealFlight(cal, CalibratedCamera(cal, np.random.default_rng(0), face_size=32), seed=0)
        sent = [flight.actuate((.2, -.1)) for _ in range(5)]
        np.testing.assert_allclose(sent[:3], 0)
        np.testing.assert_allclose(sent[3:], [(.1, -.05)] * 2)

    def test_calibrated_frames_match_the_receiver_format(self):
        import mujoco
        from simulation import RealFlight
        from sim_calibration import CalibratedCamera

        cal = synthetic_calibration()
        camera = CalibratedCamera(cal, np.random.default_rng(0), face_size=64)
        model = make_course(mujoco, "center", 3.05, realism="calibrated", calibration=cal, render_size=(64, 64))
        data = mujoco.MjData(model)
        data.qpos[2] = .5
        mujoco.mj_forward(model, data)
        flight = RealFlight(cal, camera, seed=0)
        with mujoco.Renderer(model, 64, 64) as renderer:
            first = flight.observe(renderer, data)
            second = flight.observe(renderer, data)
        self.assertEqual(first.shape, (480, 640, 3))
        self.assertEqual(first.dtype, np.uint8)
        self.assertIs(second, first)          # one frame of camera latency
        self.assertLess(first[440:].mean(), 5)   # the guard template covers the bottom rows
