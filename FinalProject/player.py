"""Replay a trained policy on demonstrations or fly it from a raw receiver frame."""

import argparse
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread

import cv2
from torch.utils.data import DataLoader, Subset

from dataloader import DEFAULT_DATA_DIR, CrazyflieILDataset
from landing import DEFAULT_LANDING_DISTANCE_M, position_log, recorded_landing
from policy import FlowMatchingPolicy, action_errors, replay_actions


DEFAULT_NAVIGATION_SECONDS = 25


def replay(args, policy):
    trials = args.trial or list(policy.val_trials)
    seed = policy.seed if args.seed is None else args.seed
    dataset = CrazyflieILDataset(args.data, trial_numbers=trials, stats=policy.stats,
                                 image_size=tuple(policy.stats["image_size"]),
                                 action_horizon=policy.model.horizon)
    found = {t["trial_number"] for t in dataset.trials}
    if missing := set(trials) - found:
        raise ValueError(f"Missing replay trials: {sorted(missing)}")
    samples = dataset.samples
    scoring_data = dataset
    landings = {}
    if args.land_after_m is not None:
        landings = {t: recorded_landing(trial["data_log"], args.land_after_m)
                    for t, trial in enumerate(dataset.trials)}
        before_landing = [j for j, (t, i) in enumerate(samples)
                          if landings[t] is None or i < landings[t]["frame_index"]]
        scoring_data = Subset(dataset, before_landing)
        samples = [samples[j] for j in before_landing]
    loader = DataLoader(scoring_data, batch_size=args.batch_size, shuffle=False)
    predicted, reference = replay_actions(policy, loader, seed=seed)
    metrics = action_errors(predicted, reference)
    if args.land_after_m is not None:
        metrics["land_after_m"] = args.land_after_m
        metrics["landing_events"] = {dataset.trials[t]["trial_number"]: event for t, event in landings.items()}
    print(json.dumps(metrics, indent=2))
    if args.video:
        from analyze_il_data import ImitationDataProcessor

        by_trial = {t: {} for t in range(len(dataset.trials))}
        for (trial_index, frame_index), command in zip(samples, predicted.tolist(), strict=True):
            by_trial[trial_index][frame_index] = command
        for trial_index, commands in by_trial.items():
            trial = dataset.trials[trial_index]
            processor = ImitationDataProcessor(trial["trial_dir"])
            meta = trial["metadata"]
            run = args.checkpoint.resolve().parent.name
            suffix = "" if args.land_after_m is None else f"-land-{args.land_after_m:g}m"
            name = f"policy_vs_pilot-{run}-{args.checkpoint.stem}-seed{seed}{suffix}.mp4"
            event = landings.get(trial_index)
            processor.create_video(meta["total_timesteps"] / meta["duration"],
                                   processor.output_dir / name, predictions=commands,
                                   landing_frame=event["frame_index"] if event else None)
    return metrics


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
                if stopped.is_set():
                    break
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
        yield updates, stopped
    finally:
        stopped.set()
        worker.join(timeout=1)


def read_command(updates, timeout):
    captured, command = updates.get(timeout=timeout)
    if isinstance(command, Exception):
        raise RuntimeError(f"Camera or policy failed: {command}") from command
    return captured, command


def drive(motion, updates, duration, rate, max_age, distance=None):
    """Send at most one command per control tick and stop on stale observations."""
    started = time.monotonic()
    deadline = started + duration
    expires = started + max_age
    while True:
        now = time.monotonic()
        if now >= deadline:
            return
        wait_until = min(deadline, expires)
        if distance is not None:
            crossing = distance.check()
            if crossing is not None:
                break
            # Monitor the estimator even while waiting for a camera prediction.
            wait_until = min(wait_until, now + 1.0 / rate)
        if now >= expires:
            raise TimeoutError("Camera command expired")
        try:
            captured, command = read_command(updates, wait_until - now)
        except Empty:
            continue
        now = time.monotonic()
        if now >= deadline:
            return
        if now >= expires or now - captured >= max_age:
            raise TimeoutError("Camera command expired")
        if distance is None:
            motion.start_linear_motion(*command)
        else:
            crossing = distance.check(lambda: motion.start_linear_motion(*command))
            if crossing is not None:
                break
        expires = captured + max_age
        next_tick = min(now + 1.0 / rate, deadline, expires)
        time.sleep(max(0.0, next_tick - time.monotonic()))
    motion.stop()
    print(f"Forward displacement {crossing:.3f} m. Starting controlled landing.")
    return crossing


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
            motion.land(velocity=speed)
        finally:
            platform.send_arming_request(False)


def live(args, policy):
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.positioning.motion_commander import MotionCommander
    from keyboard_control_IL import CONTROL_RATE_HZ, TAKEOFF_HEIGHT, VELOCITY, set_PID_controller

    with camera_commands(policy, args.camera, args.stream_url) as (updates, stop_predictions):
        try:
            read_command(updates, 15)  # Open the camera and warm up inference on the ground.
        except Empty:
            raise TimeoutError("No camera prediction during setup") from None
        cflib.crtp.init_drivers()
        with SyncCrazyflie(f"radio://0/{args.group}/2M", cf=Crazyflie(rw_cache="./cache")) as scf:
            set_PID_controller(scf)
            motion = MotionCommander(scf)
            arming = getattr(scf.cf, "supervisor", scf.cf.platform)
            with position_log(scf.cf, args.land_after_m, CONTROL_RATE_HZ, args.frame_timeout) as distance:
                if distance is not None:
                    print(f"Controlled landing after {args.land_after_m:g} m forward.")
                input("Camera ready. Press Enter to take off. Ctrl-C lands during flight. ")
                if distance is not None:
                    distance.wait_ready()
                try:
                    captured, _ = read_command(updates, args.frame_timeout)
                except Empty:
                    raise TimeoutError("No fresh camera prediction before takeoff") from None
                if time.monotonic() - captured >= args.frame_timeout:
                    raise TimeoutError("Camera prediction expired before takeoff")
                with armed_flight(arming, motion, TAKEOFF_HEIGHT, VELOCITY):
                    try:
                        if distance is not None:
                            distance.begin()
                        drive(motion, updates, args.seconds, CONTROL_RATE_HZ, args.frame_timeout, distance)
                    finally:
                        stop_predictions.set()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    offline = modes.add_parser("replay", help="Compare commands with the saved validation split")
    simulation = modes.add_parser("sim", help="Fly a rendered obstacle course in headless MuJoCo")
    flight = modes.add_parser("live", help="Run the camera and Crazyflie control loop")
    for mode in (offline, simulation, flight):
        mode.add_argument("--checkpoint", type=Path, required=True)
        mode.add_argument("--device", help="PyTorch device, e.g. cpu or cuda")
        landing_options = mode.add_mutually_exclusive_group() if mode is offline else mode
        landing_options.add_argument("--land-after-m", type=float, metavar="METERS",
                                     help=f"Begin descent after this forward displacement "
                                          f"(default {DEFAULT_LANDING_DISTANCE_M:g} m)")
        if mode is offline:
            landing_options.add_argument("--full-trial", dest="land_after_m", action="store_const", const=None,
                                         help="Score all replay frames, including those after the landing threshold")
        mode.set_defaults(land_after_m=DEFAULT_LANDING_DISTANCE_M)
    offline.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    offline.add_argument("--trial", type=int, nargs="+", help="Trial IDs (default: saved validation split)")
    offline.add_argument("--batch-size", type=int, default=64)
    offline.add_argument("--seed", type=int, help="Sampler seed (default: saved training seed)")
    offline.add_argument("--video", action="store_true", help="Write labeled pilot/policy MP4s")
    from simulation import LAYOUTS
    simulation.add_argument("--layout", nargs="+", choices=LAYOUTS, default=list(LAYOUTS))
    simulation.add_argument("--episodes", type=int, default=3, help="Policy noise seeds per layout")
    simulation.add_argument("--seed", type=int, default=0)
    simulation.add_argument("--seconds", type=float, default=DEFAULT_NAVIGATION_SECONDS,
                            help=f"Navigation time limit in seconds (default {DEFAULT_NAVIGATION_SECONDS})")
    simulation.add_argument("--video", action="store_true", help="Record the first seed of each layout")
    simulation.add_argument("--results", type=Path, help="Save per-episode JSON results")
    source = flight.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--stream-url", help="Raw 640x480 multipart MJPEG receiver URL")
    flight.add_argument("--group", type=int, required=True, help="Crazyflie radio channel")
    flight.add_argument("--seconds", type=float, default=DEFAULT_NAVIGATION_SECONDS,
                        help=f"Time limit after the takeoff hover (default {DEFAULT_NAVIGATION_SECONDS} seconds)")
    flight.add_argument("--frame-timeout", type=float, default=0.5, help="Maximum command age in seconds")
    args = parser.parse_args(argv)
    if args.land_after_m is not None and (not math.isfinite(args.land_after_m) or args.land_after_m <= 0):
        parser.error("--land-after-m must be a finite positive distance in meters")
    if args.mode == "live" and not all(math.isfinite(v) and v > 0 for v in (args.seconds, args.frame_timeout)):
        parser.error("flight duration and frame timeout must be finite and positive")
    if args.mode == "replay" and args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.mode == "sim" and (args.episodes < 1 or not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("simulation episodes and duration must be positive")
    policy = FlowMatchingPolicy.from_checkpoint(args.checkpoint, args.device)
    if args.mode == "replay":
        replay(args, policy)
    elif args.mode == "sim":
        from simulation import run_simulation
        run_simulation(args, policy)
    else:
        try:
            live(args, policy)
        except KeyboardInterrupt:
            print("Flight interrupted by the operator.")


if __name__ == "__main__":
    main()
