"""Replay a trained policy on demonstrations or fly it from a raw receiver frame."""

import argparse
import json
import math
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread

import cv2
from torch.utils.data import DataLoader

from dataloader import DEFAULT_DATA_DIR, CrazyflieILDataset
from policy import FlowMatchingPolicy, action_errors, replay_actions


def replay(args, policy):
    trials = args.trial or list(policy.val_trials)
    seed = policy.seed if args.seed is None else args.seed
    dataset = CrazyflieILDataset(args.data, trial_numbers=trials, stats=policy.stats,
                                 image_size=tuple(policy.stats["image_size"]),
                                 action_horizon=policy.model.horizon)
    found = {t["trial_number"] for t in dataset.trials}
    if missing := set(trials) - found:
        raise ValueError(f"Missing replay trials: {sorted(missing)}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    predicted, reference = replay_actions(policy, loader, seed=seed)
    print(json.dumps(action_errors(predicted, reference), indent=2))
    if args.video:
        from analyze_il_data import ImitationDataProcessor

        by_trial = defaultdict(dict)
        for (trial_index, frame_index), command in zip(dataset.samples, predicted.tolist(), strict=True):
            by_trial[trial_index][frame_index] = command
        for trial_index, commands in by_trial.items():
            trial = dataset.trials[trial_index]
            processor = ImitationDataProcessor(trial["trial_dir"])
            meta = trial["metadata"]
            run = args.checkpoint.resolve().parent.name
            name = f"policy_vs_pilot-{run}-{args.checkpoint.stem}-seed{seed}.mp4"
            processor.create_video(meta["total_timesteps"] / meta["duration"],
                                   processor.output_dir / name, predictions=commands)


@contextmanager
def camera_commands(policy, camera_index, stream_url):
    """Keep only the latest prediction. A blocked camera or model cannot block landing."""
    updates = Queue(maxsize=1)
    stopped = Event()

    def publish(value):
        try:
            updates.get_nowait()
        except Empty:
            pass
        updates.put_nowait(value)

    def capture():
        camera = None
        try:
            if stream_url:
                from MPEGstream import MJPEGStream
                camera = MJPEGStream(stream_url)
            else:
                camera = cv2.VideoCapture(camera_index)
                if not camera.isOpened():
                    raise OSError(f"Could not open camera {camera_index}")
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while not stopped.is_set():
                captured = time.monotonic()
                ok, frame = camera.read()
                if not ok:
                    raise OSError("Camera stopped returning frames")
                command = policy.plan_frame(frame)[0]
                publish((captured, tuple(float(value) for value in command)))
        except Exception as exc:
            publish((time.monotonic(), exc))
        finally:
            if camera is not None:
                camera.release()

    worker = Thread(target=capture, daemon=True)
    worker.start()
    try:
        yield updates
    finally:
        stopped.set()
        worker.join(timeout=1)


def read_command(updates, timeout):
    captured, command = updates.get(timeout=timeout)
    if isinstance(command, Exception):
        raise RuntimeError(f"Camera or policy failed: {command}") from command
    return captured, command


def drive(motion, updates, duration, rate, max_age):
    """Send at most one command per control tick and stop on stale observations."""
    started = time.monotonic()
    deadline = started + duration
    expires = started + max_age
    while True:
        now = time.monotonic()
        if now >= deadline:
            return
        if now >= expires:
            raise TimeoutError("Camera command expired")
        try:
            captured, command = read_command(updates, min(deadline, expires) - now)
        except Empty:
            continue
        now = time.monotonic()
        if now >= deadline:
            return
        if now >= expires or now - captured >= max_age:
            raise TimeoutError("Camera command expired")
        motion.start_linear_motion(*command)
        expires = captured + max_age
        next_tick = min(now + 1.0 / rate, deadline, expires)
        time.sleep(max(0.0, next_tick - time.monotonic()))


@contextmanager
def armed_flight(platform, motion, height, speed):
    try:
        platform.send_arming_request(True)
        time.sleep(1)
        motion.take_off(height, velocity=speed)
        time.sleep(3)
        yield
    finally:
        try:
            motion.land()
        finally:
            platform.send_arming_request(False)


def live(args, policy):
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.positioning.motion_commander import MotionCommander
    from keyboard_control_IL import CONTROL_RATE_HZ, TAKEOFF_HEIGHT, VELOCITY, set_PID_controller

    with camera_commands(policy, args.camera, args.stream_url) as updates:
        try:
            read_command(updates, 15)  # Open the camera and warm up inference on the ground.
        except Empty:
            raise TimeoutError("No camera prediction during setup") from None
        cflib.crtp.init_drivers()
        with SyncCrazyflie(f"radio://0/{args.group}/2M", cf=Crazyflie(rw_cache="./cache")) as scf:
            set_PID_controller(scf)
            motion = MotionCommander(scf)
            input("Camera and estimator ready. Press Enter to take off. Ctrl-C lands during flight. ")
            try:
                captured, _ = read_command(updates, args.frame_timeout)
            except Empty:
                raise TimeoutError("No fresh camera prediction before takeoff") from None
            if time.monotonic() - captured >= args.frame_timeout:
                raise TimeoutError("Camera prediction expired before takeoff")
            arming = getattr(scf.cf, "supervisor", scf.cf.platform)
            with armed_flight(arming, motion, TAKEOFF_HEIGHT, VELOCITY):
                drive(motion, updates, args.seconds, CONTROL_RATE_HZ, args.frame_timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    offline = modes.add_parser("replay", help="Compare commands with the saved validation split")
    flight = modes.add_parser("live", help="Run the camera and Crazyflie control loop")
    for mode in (offline, flight):
        mode.add_argument("--checkpoint", type=Path, required=True)
        mode.add_argument("--device", help="PyTorch device, e.g. cpu or cuda")
    offline.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    offline.add_argument("--trial", type=int, nargs="+", help="Trial IDs (default: saved validation split)")
    offline.add_argument("--batch-size", type=int, default=64)
    offline.add_argument("--seed", type=int, help="Sampler seed (default: saved training seed)")
    offline.add_argument("--video", action="store_true", help="Write labeled pilot/policy MP4s")
    source = flight.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--stream-url", help="Raw 640x480 multipart MJPEG receiver URL")
    flight.add_argument("--group", type=int, required=True, help="Crazyflie radio channel")
    flight.add_argument("--seconds", type=float, default=15, help="Time limit after the takeoff hover")
    flight.add_argument("--frame-timeout", type=float, default=0.5, help="Maximum command age in seconds")
    args = parser.parse_args()
    if args.mode == "live" and not all(math.isfinite(v) and v > 0 for v in (args.seconds, args.frame_timeout)):
        parser.error("flight duration and frame timeout must be finite and positive")
    if args.mode == "replay" and args.batch_size < 1:
        parser.error("batch size must be positive")
    policy = FlowMatchingPolicy.from_checkpoint(args.checkpoint, args.device)
    if args.mode == "replay":
        replay(args, policy)
    else:
        try:
            live(args, policy)
        except KeyboardInterrupt:
            print("Flight interrupted by the operator.")


if __name__ == "__main__":
    main()
