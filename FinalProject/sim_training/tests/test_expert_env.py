"""Privileged expert (expert/planner.py) flying the sim environment (env.py).

Flies N_COURSES seeded courses under the generation settings (randomized motion parameters, wobble on,
demo timing) in a small spawn pool (at most 3 workers; SIM_TEST_WORKERS=1 runs in-process).

    .venv/Scripts/python.exe -m unittest sim_training.tests.test_expert_env -v
"""
import unittest

import numpy as np

from sim_training.tests._pool import pmap

N_COURSES = 15
SEED0 = 500
KEYS = {(vx, vy) for vx in (0.0, 0.2) for vy in (0.0, 0.2, -0.2)}


_ENV = None


def fly(seed):
    """One expert episode on the course of SimCourse(seed=seed)."""
    global _ENV
    from sim_training.env import SimCourse
    from sim_training.expert.planner import Expert
    if _ENV is None:
        _ENV = SimCourse(seed=seed)
    else:
        # same as a fresh SimCourse(seed=seed): __init__ draws nothing from the rng, and every episode
        # re-draws the guard template; skips reloading the 46 guard images per course
        _ENV.rng = np.random.default_rng(seed)
    env = _ENV
    obs = env.reset()
    expert = Expert(env.poles, obs["pos"], env.rng)
    cmds, steps = [], 0
    while not env.done:
        cmd = expert.act(env.motion, env.t)
        cmds.append(tuple(float(c) for c in cmd))
        obs = env.step(cmd)
        steps += 1
    return dict(seed=seed, outcome=env.outcome, motif=env.motif, poles=len(env.poles), steps=steps,
                cmds=cmds, min_clearance=float(env.min_clearance), t=float(env.t),
                features_shape=tuple(np.shape(obs["features"])), x=float(env.motion.pos[0]))


class TestExpertFliesCourses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = pmap(fly, list(range(SEED0, SEED0 + N_COURSES)))

    def test_no_collision_and_finishes(self):
        summary = [(r["seed"], r["motif"], r["poles"], r["outcome"], round(r["min_clearance"], 3))
                   for r in self.results]
        for r in self.results:
            with self.subTest(seed=r["seed"], motif=r["motif"]):
                self.assertNotEqual(r["outcome"], "collision", summary)
                self.assertIn(r["outcome"], ("in_goal", "outside_goal"), summary)
                self.assertGreater(r["min_clearance"], 0.0)

    def test_mostly_in_goal(self):
        in_goal = sum(r["outcome"] == "in_goal" for r in self.results)
        self.assertGreaterEqual(in_goal, N_COURSES - 1, [(r["seed"], r["outcome"]) for r in self.results])

    def test_courses_have_poles(self):
        self.assertGreaterEqual(sum(r["poles"] > 0 for r in self.results), N_COURSES // 2)

    def test_commands_are_keyboard_actions(self):
        for r in self.results:
            bad = sorted({c for c in r["cmds"] if c not in KEYS})
            self.assertEqual(bad, [], f"seed {r['seed']}")
            self.assertTrue(r["cmds"])

    def test_observations_and_timing(self):
        for r in self.results:
            self.assertEqual(r["features_shape"], (32,))
            self.assertLess(r["t"], 35.0)
            self.assertGreaterEqual(r["x"], 3.05)


class TestEnvBasics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sim_training.env import SimCourse
        cls.SimCourse = SimCourse
        # geometric checks: nominal motion, no wobble, no heading drift
        cls.env = SimCourse(seed=0, randomize=False, wobble=False, heading=False)

    def test_given_layout_and_start(self):
        obs = self.env.reset(layout=[(1.5, 0.0)], start_y=0.1)
        self.assertEqual(self.env.motif, "given")
        np.testing.assert_allclose(obs["pos"], [0.0, 0.1])
        self.assertEqual(obs["features"].shape, (32,))
        self.assertTrue(obs["features"][:16].any())          # the pole ahead is seen

    def test_hover_does_not_move_without_wobble(self):
        self.env.reset(layout=[], start_y=0.0)
        for _ in range(10):
            self.env.step((0.0, 0.0))
        np.testing.assert_array_equal(self.env.motion.pos, [0.0, 0.0])
        self.assertFalse(self.env.done)

    def test_straight_into_pole_collides(self):
        self.env.reset(layout=[(1.0, 0.0)], start_y=0.0)
        while not self.env.done:
            self.env.step((0.2, 0.0))
        self.assertEqual(self.env.outcome, "collision")
        self.assertEqual(self.env.contact, 0)
        hit_r = self.env.hit_r
        self.assertAlmostEqual(self.env.motion.pos[0], 1.0 - hit_r, delta=0.01)

    def test_empty_course_reaches_goal(self):
        self.env.reset(layout=[], start_y=0.0)
        while not self.env.done:
            self.env.step((0.2, 0.0))
        self.assertEqual(self.env.outcome, "in_goal")
        ts = [e["timestamp"] for e in self.env.log]
        self.assertGreater(len(ts), 100)
        self.assertTrue(all(b > a for a, b in zip(ts, ts[1:])))
        self.assertTrue(all(e["action"] == [0.2, 0.0] for e in self.env.log))

    def test_sideways_leaves_turf(self):
        self.env.reset(layout=[], start_y=0.0)
        while not self.env.done:
            self.env.step((0.0, 0.2))
        self.assertEqual(self.env.outcome, "left_turf")

    def test_heading_drift_turns_the_path_and_the_camera(self):
        """heading=True: body-frame commands move the drone along its (drifting) heading, and the camera
        is yawed with it."""
        env = self.SimCourse(seed=4, randomize=False, wobble=False, heading=True)
        env.reset(layout=[(2.0, 0.0)], start_y=0.0)
        self.assertTrue(env.motion.heading_on)
        for _ in range(40):
            prev = env.motion.pos.copy()
            obs = env.step((0.2, 0.0))
            yaw = env.motion.yaw_deg
            self.assertLessEqual(abs(yaw), env.params["heading"]["max_abs_deg"])
            step = obs["pos"] - prev
            if np.linalg.norm(step) > 1e-4:                  # direction of travel ~ heading (slow drift)
                self.assertAlmostEqual(np.degrees(np.arctan2(step[1], step[0])), yaw, delta=1.0)
            x, y = env.motion.pos
            nose, left = env.motion.tilt_deg()
            np.testing.assert_array_equal(obs["mask"], env.camera.mask((x, y, env.height), env.poles, yaw, nose, left))

    def test_same_seed_same_episode(self):
        """Two fresh envs with one seed agree, and so does a used env re-seeded (as fly() does)."""
        def run(env):
            obs = env.reset()
            traj = [obs["pos"].copy()]
            for k in range(30):
                obs = env.step((0.2, 0.2 if k % 10 < 5 else -0.2))
                traj.append(obs["pos"].copy())
            return env.poles, np.array(traj), obs["features"].copy()

        a, b = self.SimCourse(seed=3), self.SimCourse(seed=3)
        out = [run(a), run(b)]
        a.rng = np.random.default_rng(3)                   # used env, re-seeded
        out.append(run(a))
        for other in out[1:]:
            self.assertEqual(out[0][0], other[0])
            np.testing.assert_array_equal(out[0][1], other[1])
            np.testing.assert_array_equal(out[0][2], other[2])


if __name__ == "__main__":
    unittest.main()
