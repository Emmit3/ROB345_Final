"""Forward displacement for the course landing rule, shared by replay, simulation and flight."""

import math
import time
from contextlib import contextmanager
from threading import Event, Lock


DEFAULT_LANDING_DISTANCE_M = 3.05  # 305 cm forward from the starting hover


class ForwardDistance:
    def __init__(self, target_m, start_x):
        if not math.isfinite(target_m) or target_m <= 0 or not math.isfinite(start_x):
            raise ValueError("Landing needs a finite positive distance and a finite starting x")
        self.target_m = target_m
        self.start_x = start_x
        self.crossing_m = None

    def observe(self, x):
        if not math.isfinite(x):
            raise ValueError("Non-finite forward position estimate")
        displacement = x - self.start_x
        if self.crossing_m is None and displacement >= self.target_m:
            self.crossing_m = displacement
        return self.crossing_m


def recorded_landing(log, target_m):
    """Return the first crossing in the original recording, including trimmed frames."""
    rule = ForwardDistance(target_m, log[0]["state"]["x"])
    for index, entry in enumerate(log):
        distance = rule.observe(entry["state"]["x"])
        if distance is not None:
            return dict(frame_index=index, timestamp_s=entry["timestamp"], forward_m=distance)
    return None


class LiveDistance:
    """Receive estimator samples on the radio thread and hand off motion on the control thread."""
    def __init__(self, target_m, max_age):
        self.target_m = target_m
        self.max_age = max_age
        self.ready = Event()
        self.lock = Lock()
        self.x = None
        self.updated = None
        self.error = None
        self.rule = None

    def update(self, x):
        with self.lock:
            if not math.isfinite(x):
                self.error = "Non-finite stateEstimate.x"
            else:
                self.x, self.updated = x, time.monotonic()
                if self.rule is not None:
                    self.rule.observe(x)
            self.ready.set()

    def _check_position(self):
        if self.error:
            raise ValueError(self.error)
        if self.updated is None or time.monotonic() - self.updated >= self.max_age:
            raise TimeoutError("Forward position estimate expired")

    def wait_ready(self):
        if not self.ready.wait(timeout=max(2.0, self.max_age)):
            raise TimeoutError("Missing stateEstimate.x before takeoff")
        with self.lock:
            self._check_position()

    def begin(self):
        """Anchor to the fresh position after takeoff, estimator reset, and stabilized hover."""
        with self.lock:
            self._check_position()
            self.rule = ForwardDistance(self.target_m, self.x)
            return self.x

    def check(self, send=None):
        """Send a pending command only while below the latched threshold."""
        with self.lock:
            self._check_position()
            crossing = self.rule.crossing_m
            if crossing is None and send is not None:
                send()
            return crossing


@contextmanager
def position_log(cf, target_m, rate, max_age, observe_pose=None, observe_xy=None):
    if target_m is None:
        yield None
        return

    from cflib.crazyflie.log import LogConfig

    position = LiveDistance(target_m, max_age)
    config = LogConfig(name="CourseDistance", period_in_ms=round(1000 / rate))
    config.add_variable("stateEstimate.x", "float")
    if observe_pose is not None or observe_xy is not None:
        config.add_variable("stateEstimate.y", "float")
    if observe_pose is not None:
        config.add_variable("stateEstimate.z", "float")
        config.add_variable("stateEstimate.vx", "float")
        config.add_variable("stateEstimate.vy", "float")
        config.add_variable("stabilizer.yaw", "float")
    cf.log.add_config(config)

    def receive(timestamp, data, config):
        arrival = time.perf_counter()
        position.update(data["stateEstimate.x"])
        if observe_xy is not None:
            observe_xy(data["stateEstimate.x"], data["stateEstimate.y"])
        if observe_pose is not None:
            observe_pose(arrival, timestamp, tuple(data[f"stateEstimate.{axis}"] for axis in "xyz"),
                         (data["stateEstimate.vx"], data["stateEstimate.vy"]), data["stabilizer.yaw"])

    config.data_received_cb.add_callback(receive)
    config.start()
    try:
        yield position
    finally:
        config.stop()
