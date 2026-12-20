"""The first sim environment: random pole course + real motion model + real decision timing +
pole features from geometry. One episode = takeoff already done, fly until the 3.05 m line,
a collision, leaving the turf, or a timeout.

    env = SimCourse(seed=0)
    obs = env.reset()                    # obs["features"]: the 32 pole features, as real flights give
    while not env.done:
        obs = env.step(command)          # command (vx, vy) in m/s, body frame
"""
import numpy as np

from sim_training.motion.model import MotionModel, draw_axes, load_params
from sim_training.motion.timing import DecisionClock
from sim_training.scene.layouts import COURSE, SCENE, random_layout
from sim_training.scene.pole_camera import PoleCamera

TIMEOUT_S = 35.0


class SimCourse:
    def __init__(self, seed=0, profile="demo", randomize=True, camera_step=4, wobble=True, heading=True):
        self.rng = np.random.default_rng(seed)
        self.params = load_params()
        self.profile, self.randomize, self.wobble, self.heading = profile, randomize, wobble, heading
        self.camera = PoleCamera(step=camera_step)
        self.hit_r = SCENE["pole_radius_m"] + SCENE["guard_radius_m"]

    def reset(self, layout=None, start_y=None):
        rng = self.rng
        if layout is None:
            self.poles, self.motif = random_layout(rng)
        else:
            self.poles, self.motif = list(layout), "given"
        self.axes = draw_axes(self.params, rng if self.randomize else None)
        self.motion = MotionModel(self.params, self.axes, rng, wobble=self.wobble, heading=self.heading)
        y0 = float(rng.normal(0, 0.04)) if start_y is None else start_y
        self.motion.reset((0.0, y0))
        self.height = float(rng.uniform(*self.params["height_m"]))
        self.clock = DecisionClock(self.profile, rng)
        self.camera.new_episode(rng)
        self.t = 0.0
        self.done, self.outcome, self.contact = False, None, None
        self.log = []
        self.min_clearance = np.inf
        return self.observe()

    def observe(self):
        x, y = self.motion.pos
        nose, left = self.motion.tilt_deg()
        mask = self.camera.mask((x, y, self.height), self.poles, self.motion.yaw_deg, nose, left)
        self.last = dict(t=self.t, pos=self.motion.pos.copy(), vel=self.motion.velocity.copy(),
                         tilt=(nose, left), mask=mask, features=self.camera.features(mask))
        return self.last

    def step(self, command):
        """Send `command` for the frame just observed; advance to the next frame and observe it."""
        cmd = np.asarray(command, float)[:2]
        o = self.last
        self.log.append(dict(timestamp=round(o["t"], 4), pos=o["pos"].tolist(), vel=o["vel"].tolist(),
                             tilt=list(o["tilt"]), action=cmd.tolist(), features=o["features"]))
        self.motion.command(self.t + self.clock.next_latency(), cmd)
        t_next = self.t + self.clock.next_gap()
        P = np.array(self.poles) if self.poles else None
        lo, hi = COURSE["turf_y"]
        for pos in self.motion.advance(t_next):
            if P is not None:
                d = np.min(np.linalg.norm(P - pos, axis=1))
                self.min_clearance = min(self.min_clearance, d - self.hit_r)
                if d < self.hit_r:
                    self._end("collision", contact=int(np.argmin(np.linalg.norm(P - pos, axis=1))))
                    break
            if not (lo + SCENE["guard_radius_m"] < pos[1] < hi - SCENE["guard_radius_m"]):
                self._end("left_turf")
                break
            if pos[0] >= COURSE["goal_x"]:
                inside = abs(pos[1]) <= COURSE["goal_half"]
                self._end("in_goal" if inside else "outside_goal")
                break
        self.t = self.motion.t
        if not self.done and self.t >= TIMEOUT_S:
            self._end("timeout")
        return self.observe()

    def _end(self, outcome, contact=None):
        self.done, self.outcome, self.contact = True, outcome, contact
