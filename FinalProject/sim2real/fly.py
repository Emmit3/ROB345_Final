"""Fly the sim-trained depth policy on the real Crazyflie (or dry-run it with the camera only).

Pipeline every frame (runs on the Mac, like player.py):
    receiver frame 480x640 -> crop top 110 rows -> Depth Anything V2 Metric-Indoor-Small
    -> 32-ray scan (10th percentile within +-30 rows of the horizon) -> scale-free feature
    + Flow-deck x, y, vx, vy since takeoff + last 6 commands sent + dropout flag
    -> policy MLP -> [vx, vy] (m/s, capped at 0.25), vz = yaw rate = 0.

Safety is player.py's: camera and estimator are checked on the ground, Enter to take off,
Ctrl-C / time limit / stale camera / stale estimator -> land and disarm. The flight hands
off to the scripted descent at --land-after-m (default 2.5 m, the distance it was trained for).

ASSUMPTIONS NOT CHECKED ON HARDWARE (see the thread): the real lens has the sim's 96 deg
horizontal field of view; the dropout detector (very dark, or pixel noise above the 99th
percentile of the recorded flights) catches the analog dropouts.

Dry run first (no radio, hold the drone and walk it past a pole; prints the commands):
    conda activate mae345-il
    python sim2real/fly.py --checkpoint sim2real/checkpoints/smw-depth.pt --camera 0 --dry-run
Flight:
    python sim2real/fly.py --checkpoint sim2real/checkpoints/smw-depth.pt --camera 0 --group <channel>
"""

import argparse
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import core as C  # noqa: E402
import sim as S  # noqa: E402
from train_smw import Policy  # noqa: E402

CROP = 110
HORIZON = 240 - CROP
DARK, NOISY = 30.0, 15.4          # dropout detector thresholds (mean gray; mean |pixel - 5x5 blur|), 160x92 gray
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


class FlightState:
    """Flow-deck estimate, anchored at the start of the policy's control (after the hover)."""
    def __init__(self):
        self.lock = Lock()
        self.raw = None
        self.origin = None

    def update(self, x, y, vx, vy):
        with self.lock:
            self.raw = (x, y, vx, vy)

    def anchor(self):
        with self.lock:
            self.origin = self.raw

    def read(self):
        with self.lock:
            if self.raw is None or self.origin is None:
                return 0.0, 0.0, 0.0, 0.0
            x, y, vx, vy = self.raw
            return x - self.origin[0], y - self.origin[1], vx, vy


class DepthPolicy:
    """Same interface player.py expects: plan_frame(frame_bgr, lateral_m=...) -> [[vx, vy, vz, yaw_rate]]."""
    def __init__(self, checkpoint, state, input_hw=(252, 406), device=None, verbose=False):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.policy = Policy().eval()
        self.policy.load_state_dict(torch.load(checkpoint, map_location="cpu")["policy"])
        self.proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
        self.depth = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(self.device).eval()
        self.input_hw = input_hw
        f = 320 / math.tan(S.CAMERA_HFOV / 2)
        self.cols = np.clip(np.round(320 - f * np.tan(C.BEARINGS.numpy())).astype(int), 0, 639)
        self.state = state
        self.hist = np.zeros((C.HIST_OBS, 2), np.float32)
        self.last_feat = None
        self.verbose = verbose

    @staticmethod
    def dropout(rgb):
        g = cv2.cvtColor(cv2.resize(rgb, (160, 92), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
        return g.mean() < DARK or np.abs(g - cv2.blur(g, (5, 5))).mean() > NOISY

    @torch.no_grad()
    def scan(self, rgb):
        h, w = self.input_hw
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - np.array(self.proc.image_mean)) / np.array(self.proc.image_std)
        x = torch.from_numpy(x.transpose(2, 0, 1)).float()[None].to(self.device)
        d = self.depth(pixel_values=x).predicted_depth                        # (1, h, w)
        d = torch.nn.functional.interpolate(d[:, None], size=rgb.shape[:2], mode="bilinear")[0, 0].cpu().numpy()
        band = d[max(HORIZON - 30, 0):HORIZON + 30]
        s = np.percentile(band, 10, axis=0)[self.cols]
        return C.scan_feature(torch.tensor(s)[None].clamp(0.05, C.MAX_RANGE), torch.ones(1))[0]

    def plan_frame(self, frame_bgr, generator=None, lateral_m=None):
        """frame_bgr=None means no new frame arrived this tick: treated as a video dropout
        (the policy saw dropouts in training: it keeps the last scan and the flag is 1)."""
        if frame_bgr is None:
            out = True
        else:
            if frame_bgr.shape[:2] != (480, 640):
                frame_bgr = cv2.resize(frame_bgr, (640, 480))
            rgb = cv2.cvtColor(frame_bgr[CROP:], cv2.COLOR_BGR2RGB)
            out = self.dropout(rgb)
        if out and self.last_feat is not None:
            feat = self.last_feat
        elif frame_bgr is None:
            feat = torch.zeros(C.N_RAYS)      # no frame seen yet: flat scan (only during warm-up)
        else:
            feat = self.scan(rgb)
            self.last_feat = feat
        dx, dy, vx, vy = self.state.read()
        prop = np.concatenate([[float(out)], [dx / 2.5, dy / 0.5], [vx / 0.3, vy / 0.3], self.hist.reshape(-1) / 0.3])
        obs = torch.cat([feat, torch.tensor(prop, dtype=torch.float32)])[None]
        with torch.no_grad():
            a = self.policy(obs)[0].numpy()
        self.hist = np.concatenate([self.hist[1:], a[None]])
        if self.verbose:
            print(f"dropout {int(out)}  x {dx:+.2f} y {dy:+.2f}  ->  vx {a[0]:+.3f}  vy {a[1]:+.3f}", flush=True)
        return np.array([[a[0], a[1], 0.0, 0.0]], np.float32)


@contextmanager
def state_log(cf, state, rate):
    from cflib.crazyflie.log import LogConfig
    config = LogConfig(name="PolicyState", period_in_ms=round(1000 / rate))
    for v in ("stateEstimate.x", "stateEstimate.y", "stateEstimate.vx", "stateEstimate.vy"):
        config.add_variable(v, "float")
    cf.log.add_config(config)
    config.data_received_cb.add_callback(lambda ts, d, cfg: state.update(
        d["stateEstimate.x"], d["stateEstimate.y"], d["stateEstimate.vx"], d["stateEstimate.vy"]))
    config.start()
    try:
        yield
    finally:
        config.stop()


def dry_run(args, policy):
    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")
    print("Dry run: no radio. Ctrl-C to stop.")
    try:
        while True:
            t = time.monotonic()
            ok, frame = cam.read()
            if not ok:
                raise SystemExit("Camera stopped returning frames")
            a = policy.plan_frame(frame)[0]
            print(f"   {1000 * (time.monotonic() - t):.0f} ms per frame", flush=True)
            # Live window: camera, the horizon band the scan reads, the scan, and the command.
            view = frame.copy()
            cv2.rectangle(view, (0, 240 - 30), (639, 240 + 30), (0, 255, 255), 1)
            if policy.last_feat is not None:
                f = policy.last_feat.numpy()
                pts = np.stack([policy.cols, 470 - (f + 2) / 4 * 150], 1).astype(np.int32)
                cv2.polylines(view, [pts], False, (0, 0, 255), 2)
            cv2.arrowedLine(view, (320, 400), (int(320 - 600 * a[1]), int(400 - 600 * a[0])), (0, 255, 0), 3)
            cv2.putText(view, f"vx {a[0]:+.2f}  vy {a[1]:+.2f}  (q quits)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0), 2)
            cv2.imshow("fly.py dry run", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        cv2.destroyAllWindows()


class LatestFrame:
    """Camera reader thread. Keeps only the newest frame; never blocks the control loop."""
    def __init__(self, camera_index, stream_url):
        from threading import Thread
        self.lock, self.frame, self.stamp, self.error, self.stop = Lock(), None, None, None, False
        if stream_url:
            from MPEGstream import MJPEGStream
            self.cam = MJPEGStream(stream_url)
        else:
            self.cam = cv2.VideoCapture(camera_index)
            if not self.cam.isOpened():
                raise OSError(f"Could not open camera {camera_index}")
            self.cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop:
            ok, frame = self.cam.read()
            if ok:
                with self.lock:
                    self.frame, self.stamp = frame, time.perf_counter()
            else:
                time.sleep(0.01)   # no signal: keep trying, the control loop counts it as a dropout

    def take(self):
        """(frame or None, seconds since the last frame). A frame is returned once only."""
        with self.lock:
            f, self.frame = self.frame, None
            age = math.inf if self.stamp is None else time.perf_counter() - self.stamp
        return f, age

    def close(self):
        self.stop = True
        self.thread.join(timeout=1)
        self.cam.release()


def control(motion, cam, policy, distance, rate, seconds, max_blind):
    """20 Hz loop. Each tick: newest frame if one arrived, else a dropout step.
    Lands (by returning) at the forward distance or time limit; raises if blind > max_blind s."""
    end = time.perf_counter() + seconds
    blind = 0
    while time.perf_counter() < end:
        tick = time.perf_counter()
        frame, age = cam.take()
        if age > max_blind:
            raise TimeoutError(f"No camera frame for {age:.1f} s (limit --max-blind {max_blind})")
        blind = 0 if frame is not None else blind + 1
        a = policy.plan_frame(frame)[0]
        crossing = distance.check(lambda: motion.start_linear_motion(float(a[0]), float(a[1]), 0.0, 0.0))
        if crossing is not None:
            motion.stop()
            print(f"Forward displacement {crossing:.3f} m. Starting controlled landing.")
            return
        time.sleep(max(0.0, tick + 1.0 / rate - time.perf_counter()))
    print("Time limit reached.")


def live(args, policy, state):
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.positioning.motion_commander import MotionCommander
    from keyboard_control_IL import CONTROL_RATE_HZ, TAKEOFF_HEIGHT, VELOCITY, set_PID_controller
    from landing import position_log
    from player import armed_flight

    cam = LatestFrame(args.camera, args.stream_url)
    try:
        t0 = time.perf_counter()
        while cam.take()[1] > 1.0:          # wait for the first frame
            if time.perf_counter() - t0 > 15:
                raise TimeoutError("No camera frame during setup")
            time.sleep(0.05)
        policy.plan_frame(None)             # warm up
        cflib.crtp.init_drivers()
        with SyncCrazyflie(f"radio://0/{args.group}/2M", cf=Crazyflie(rw_cache="./cache")) as scf:
            set_PID_controller(scf)
            motion = MotionCommander(scf)
            arming = getattr(scf.cf, "supervisor", scf.cf.platform)
            with state_log(scf.cf, state, CONTROL_RATE_HZ), \
                    position_log(scf.cf, args.land_after_m, CONTROL_RATE_HZ, args.state_timeout) as distance:
                input("Camera and estimator ready. Press Enter to take off. Ctrl-C lands during flight. ")
                distance.wait_ready()
                with armed_flight(arming, motion, TAKEOFF_HEIGHT, VELOCITY, None):
                    distance.begin()
                    state.anchor()
                    policy.hist[:] = 0
                    policy.last_feat = None
                    frame = None
                    while frame is None:            # first scan from a real frame after the hover
                        frame, age = cam.take()
                        if age > args.max_blind:
                            raise TimeoutError("No camera frame after takeoff")
                        time.sleep(0.01)
                    policy.plan_frame(frame)
                    control(motion, cam, policy, distance, CONTROL_RATE_HZ, args.seconds, args.max_blind)
    finally:
        cam.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--stream-url")
    ap.add_argument("--group", type=int, help="Crazyflie radio channel (not needed for --dry-run)")
    ap.add_argument("--land-after-m", type=float, default=2.5)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--max-blind", type=float, default=1.5,
                    help="land if no camera frame at all for this many seconds (shorter gaps fly as dropouts)")
    ap.add_argument("--state-timeout", type=float, default=0.5, help="land if the position estimate is older than this")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    state = FlightState()
    policy = DepthPolicy(args.checkpoint, state, verbose=True)
    if args.dry_run:
        dry_run(args, policy)
    else:
        if args.group is None:
            raise SystemExit("--group is required to fly")
        live(args, policy, state)


if __name__ == "__main__":
    main()
