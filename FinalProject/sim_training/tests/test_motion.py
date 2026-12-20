"""Motion model (2nd-order + delay + AR(1) wobble) and decision clock tests.

    .venv/Scripts/python.exe -m unittest sim_training.tests.test_motion -v
"""
import math
import unittest

import numpy as np

from sim_training.motion.model import AXES, SUBSTEP, MotionModel, draw_axes, load_params
from sim_training.motion.timing import HERE as TIMING_HERE, DecisionClock


def make_axes(gain=1.0, wn=6.5, zeta=0.5, delay=0.08, wobble_std=0.0, **per_axis):
    """Axes dict for both axes; per_axis overrides e.g. lateral=dict(delay_s=0.1)."""
    out = {}
    for name in AXES:
        a = dict(gain=gain, wn=wn, zeta=zeta, delay_s=delay, wobble_std=wobble_std)
        a.update(per_axis.get(name, {}))
        out[name] = a
    return out


def step_response(model, u, t_end, t_sent=0.0):
    """Send u at t_sent, integrate to t_end; returns times, controller velocities v (no wobble), positions."""
    model.command(t_sent, u)
    ts, vs, ps = [], [], []
    for p in model.advance(t_end):
        ts.append(model.t)
        vs.append(model.v.copy())
        ps.append(p.copy())
    return np.array(ts), np.array(vs), np.array(ps)


class TestParams(unittest.TestCase):
    def setUp(self):
        self.params = load_params()

    def test_nominal_axes(self):
        axes = draw_axes(self.params)
        for name in AXES:
            for k in ("gain", "wn", "zeta", "delay_s", "wobble_std"):
                self.assertEqual(axes[name][k], float(self.params[name][k]))

    def test_random_axes_inside_ranges(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            axes = draw_axes(self.params, rng)
            for name in AXES:
                for k, (lo, hi) in self.params[name]["range"].items():
                    self.assertGreaterEqual(axes[name][k], lo - 1e-12)
                    self.assertLessEqual(axes[name][k], hi + 1e-12)


class TestStepResponse(unittest.TestCase):
    def setUp(self):
        self.params = load_params()

    def model(self, axes, wobble=False, seed=0):
        return MotionModel(self.params, axes, np.random.default_rng(seed), wobble=wobble)

    def test_steady_state_reaches_gain(self):
        axes = make_axes(**{"forward": dict(gain=1.008), "lateral": dict(gain=0.951)})
        m = self.model(axes)
        u = np.array([0.2, -0.2])
        _, vs, _ = step_response(m, u, 4.0)
        expected = np.array([1.008, 0.951]) * u
        np.testing.assert_allclose(vs[-1], expected, atol=2e-4)
        np.testing.assert_allclose(m.velocity, expected, atol=2e-4)     # wobble off: velocity == v

    def test_peak_overshoot_matches_analytic(self):
        for zeta in (0.3, 0.4, 0.5, 0.6, 0.7):
            with self.subTest(zeta=zeta):
                m = self.model(make_axes(gain=1.0, wn=6.5, zeta=zeta, delay=0.05))
                _, vs, _ = step_response(m, np.array([0.2, 0.2]), 4.0)
                overshoot = vs[:, 1].max() / 0.2 - 1.0
                analytic = math.exp(-math.pi * zeta / math.sqrt(1 - zeta ** 2))
                self.assertAlmostEqual(overshoot, analytic, delta=0.01,
                                       msg=f"zeta {zeta}: overshoot {overshoot:.4f} vs analytic {analytic:.4f}")

    def test_nominal_lateral_overshoot_about_16_percent(self):
        axes = draw_axes(self.params)                                     # lateral zeta 0.5 nominal
        self.assertEqual(axes["lateral"]["zeta"], 0.5)
        m = self.model(axes)
        _, vs, _ = step_response(m, np.array([0.0, 0.2]), 4.0)
        peak = vs[:, 1].max() / (axes["lateral"]["gain"] * 0.2)
        self.assertAlmostEqual(peak, 1.163, delta=0.01)

    def test_peak_time_matches_analytic(self):
        zeta, wn, delay = 0.5, 6.5, 0.08
        m = self.model(make_axes(zeta=zeta, wn=wn, delay=delay))
        ts, vs, _ = step_response(m, np.array([0.2, 0.2]), 3.0)
        t_peak = ts[np.argmax(vs[:, 0])]
        analytic = delay + math.pi / (wn * math.sqrt(1 - zeta ** 2))
        self.assertAlmostEqual(t_peak, analytic, delta=0.02)

    def test_nothing_moves_before_delay(self):
        axes = make_axes(**{"forward": dict(delay_s=0.03), "lateral": dict(delay_s=0.12)})
        m = self.model(axes)
        ts, vs, ps = step_response(m, np.array([0.2, 0.2]), 0.3, t_sent=0.05)
        # forward acts at 0.08, lateral at 0.17 (state after a substep starting at t reflects acting(t))
        fwd_quiet = ts <= 0.08 - 1e-9
        lat_quiet = ts <= 0.17 - 1e-9
        self.assertTrue(fwd_quiet.any() and lat_quiet.any())
        np.testing.assert_array_equal(vs[fwd_quiet, 0], 0.0)
        np.testing.assert_array_equal(ps[fwd_quiet, 0], 0.0)
        np.testing.assert_array_equal(vs[lat_quiet, 1], 0.0)
        np.testing.assert_array_equal(ps[lat_quiet, 1], 0.0)
        # ... and both move afterwards; forward starts first
        self.assertGreater(vs[ts > 0.09, 0][0], 0.0)
        self.assertGreater(vs[ts > 0.18, 1][0], 0.0)
        self.assertGreater(vs[(ts > 0.09) & (ts < 0.17), 0].min(), 0.0)

    def test_acting_selects_by_delay(self):
        m = self.model(make_axes(**{"forward": dict(delay_s=0.02), "lateral": dict(delay_s=0.1)}))
        m.command(1.0, (0.2, 0.2))
        np.testing.assert_array_equal(m.acting(1.01), [0.0, 0.0])
        np.testing.assert_array_equal(m.acting(1.05), [0.2, 0.0])
        np.testing.assert_array_equal(m.acting(1.10), [0.2, 0.2])

    def test_acting_is_read_only(self):
        """Querying future times (as the expert does) must not consume queued commands."""
        axes = make_axes(delay=0.08)
        a, b = self.model(axes), self.model(axes)
        for m in (a, b):
            m.command(0.0, (0.2, 0.0))
            m.command(0.3, (0.0, 0.2))
            m.command(0.6, (0.2, -0.2))
        before = [(t, u.copy()) for t, u in a.cmds]
        for t in np.linspace(0.0, 5.0, 251):                 # far-future and in-between queries
            a.acting(t)
        np.testing.assert_array_equal(a.acting(0.2), [0.2, 0.0])
        np.testing.assert_array_equal(a.acting(0.5), [0.0, 0.2])
        np.testing.assert_array_equal(a.acting(10.0), [0.2, -0.2])
        self.assertEqual(len(a.cmds), len(before))
        for (t0, u0), (t1, u1) in zip(before, a.cmds):
            self.assertEqual(t0, t1)
            np.testing.assert_array_equal(u0, u1)
        # interleave queries with integration: trajectory identical to an unqueried twin
        pa, pb = [], []
        t = 0.0
        while t < 1.5 - 1e-9:
            t += 0.057
            for s in np.linspace(t, t + 2.0, 20):
                a.acting(s)
            pa += [p.copy() for p in a.advance(t)]
            pb += [p.copy() for p in b.advance(t)]
        np.testing.assert_array_equal(np.array(pa), np.array(pb))

    def test_prune_keeps_acting_command(self):
        m = self.model(make_axes(delay=0.08))
        for k in range(20):
            m.command(0.05 * k, (0.2 if k % 2 else 0.0, 0.0))
        list(m.advance(0.5))
        self.assertLessEqual(len(m.cmds), 20)
        for t in np.linspace(m.t, m.t + 1.0, 50):
            # newest command whose delay has passed, by brute force over the full history
            k = max([-1] + [k for k in range(20) if 0.05 * k + 0.08 <= t])
            want = 0.0 if k < 0 else (0.2 if k % 2 else 0.0)
            self.assertEqual(m.acting(t)[0], want)

    def test_position_integrates_velocity(self):
        for wobble in (False, True):
            with self.subTest(wobble=wobble):
                axes = make_axes(wobble_std=0.02)
                m = self.model(axes, wobble=wobble, seed=3)
                m.reset(pos=(0.5, -0.25))
                m.command(0.0, (0.2, -0.2))
                prev = m.pos.copy()
                prev_t = m.t
                total = np.zeros(2)
                for p in m.advance(2.0):
                    h = m.t - prev_t
                    np.testing.assert_allclose(p - prev, h * m.velocity, atol=1e-12)
                    total += h * m.velocity
                    prev, prev_t = p.copy(), m.t
                np.testing.assert_allclose(m.pos, np.array([0.5, -0.25]) + total, atol=1e-12)
                self.assertAlmostEqual(m.t, 2.0, places=9)

    def test_position_after_long_step(self):
        """Constant-velocity phase: distance grows at g*u; total matches the analytic ramp (delay lag)."""
        m = self.model(make_axes(gain=1.0, wn=6.5, zeta=0.5, delay=0.08))
        step_response(m, np.array([0.2, 0.0]), 5.0)
        # x(t) -> g u (t - D - 2 zeta / wn) for a 2nd-order system after transients
        expected = 0.2 * (5.0 - 0.08 - 2 * 0.5 / 6.5)
        self.assertAlmostEqual(m.pos[0], expected, delta=0.003)
        self.assertEqual(m.pos[1], 0.0)

    def test_partial_substep_lands_on_t_end(self):
        m = self.model(make_axes())
        m.command(0.0, (0.2, 0.2))
        for t_end in (0.0123, 0.057, 0.1, 0.10001, 0.2345):
            list(m.advance(t_end))
            self.assertAlmostEqual(m.t, t_end, places=9)

    def test_wobble_deterministic_and_bounded(self):
        axes = make_axes(wobble_std=0.02)
        runs = []
        for _ in range(2):
            m = self.model(axes, wobble=True, seed=11)
            list(m.advance(20.0))
            runs.append((m.pos.copy(), m.d.copy()))
        np.testing.assert_array_equal(runs[0][0], runs[1][0])
        # stationary AR(1): wobble std ~ wobble_std
        m = self.model(axes, wobble=True, seed=5)
        ds = []
        for _ in m.advance(60.0):
            ds.append(m.d.copy())
        std = np.std(np.array(ds)[400:], axis=0)
        np.testing.assert_allclose(std, 0.02, rtol=0.25)

    def test_heading_off_keeps_zero_yaw(self):
        m = self.model(make_axes(wobble_std=0.02), wobble=True, seed=2)
        self.assertFalse(m.heading_on)
        m.command(0.0, (0.2, 0.2))
        for _ in m.advance(3.0):
            self.assertEqual(m.yaw_deg, 0.0)
        np.testing.assert_array_equal(m.to_world(np.array([0.3, -0.1])), [0.3, -0.1])

    def test_heading_on_positions_integrate_world_velocity(self):
        if "heading" not in self.params:
            self.skipTest("no heading parameters")
        lim = self.params["heading"]["max_abs_deg"]
        for seed in range(5):
            with self.subTest(seed=seed):
                m = MotionModel(self.params, make_axes(wobble_std=0.02), np.random.default_rng(seed),
                                wobble=True, heading=True)
                self.assertTrue(m.heading_on)
                m.command(0.0, (0.2, 0.1))
                prev, prev_t = m.pos.copy(), m.t
                for p in m.advance(10.0):
                    h = m.t - prev_t
                    np.testing.assert_allclose(p - prev, h * m.to_world(m.velocity), atol=1e-12)
                    self.assertLessEqual(abs(m.yaw_deg), lim)
                    prev, prev_t = p.copy(), m.t
                # body speed is preserved by the rotation
                v = m.velocity
                self.assertAlmostEqual(np.linalg.norm(m.to_world(v)), np.linalg.norm(v), places=12)

    def test_to_world_rotation_sign(self):
        m = self.model(make_axes())
        m.yaw_deg = 90.0                           # nose turned left: body forward is world +y
        np.testing.assert_allclose(m.to_world(np.array([1.0, 0.0])), [0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(m.to_world(np.array([[0.0, 1.0]])), [[-1.0, 0.0]], atol=1e-12)

    def test_heading_seeded_deterministic(self):
        if "heading" not in self.params:
            self.skipTest("no heading parameters")
        out = []
        for _ in range(2):
            m = MotionModel(self.params, make_axes(wobble_std=0.02), np.random.default_rng(9), heading=True)
            m.command(0.0, (0.2, 0.0))
            list(m.advance(5.0))
            out.append((m.pos.copy(), m.yaw_deg))
        np.testing.assert_array_equal(out[0][0], out[1][0])
        self.assertEqual(out[0][1], out[1][1])

    def test_tilt_sign(self):
        m = self.model(make_axes(delay=0.0))
        m.command(0.0, (0.2, 0.2))
        list(m.advance(0.05))                     # accelerating forward and left
        nose, left = m.tilt_deg()
        self.assertGreater(nose, 0.0)             # accelerating forward -> nose down
        self.assertGreater(left, 0.0)             # accelerating left -> left side down


class TestDecisionClock(unittest.TestCase):
    def setUp(self):
        self.z = np.load(TIMING_HERE / "timing.npz")

    def test_demo_profile_zero_latency(self):
        c = DecisionClock("demo", np.random.default_rng(0))
        self.assertTrue(all(c.next_latency() == 0.0 for _ in range(100)))

    def test_demo_gaps_positive_median_matches_recording(self):
        c = DecisionClock("demo", np.random.default_rng(1))
        g = np.array([c.next_gap() for _ in range(4000)])
        self.assertTrue((g > 0).all())
        rec = float(np.median(self.z["demo_gaps"]))
        self.assertAlmostEqual(float(np.median(g)), rec, delta=0.003)
        self.assertAlmostEqual(rec, 1 / 17.7, delta=0.003)        # demos recorded at ~17.7 Hz

    def test_autonomous_profile(self):
        c = DecisionClock("autonomous", np.random.default_rng(2))
        lat = np.array([c.next_latency() for _ in range(2000)])
        g = np.array([c.next_gap() for _ in range(4000)])
        self.assertTrue((lat > 0).all())
        self.assertTrue((g > 0).all())
        self.assertAlmostEqual(float(np.median(g)), float(np.median(self.z["auto_gaps"])), delta=0.003)
        self.assertAlmostEqual(float(np.median(lat)), 0.037, delta=0.005)    # SPEC: 37 ms image-to-command

    def test_seeded_clock_is_deterministic(self):
        a = DecisionClock("autonomous", np.random.default_rng(7))
        b = DecisionClock("autonomous", np.random.default_rng(7))
        self.assertEqual([a.next_gap() for _ in range(50)], [b.next_gap() for _ in range(50)])


if __name__ == "__main__":
    unittest.main()
