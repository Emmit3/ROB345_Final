"""Replay a trained policy on demonstrations or fly it from a raw receiver frame."""

import argparse
import json
import math
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread

import cv2
from torch.utils.data import DataLoader, Subset

from dataloader import DEFAULT_DATA_DIR, CrazyflieILDataset
from landing import DEFAULT_LANDING_DISTANCE_M, position_log, recorded_landing
from policy import FlowMatchingPolicy, SteadyPolicy, action_errors, replay_actions


DEFAULT_NAVIGATION_SECONDS = 25
DEFAULT_FLIGHT_LOGS = Path(__file__).resolve().parent / "runs" / "real" / "pole-flow"


def replay(args, policy):
    trials = args.trial or list(policy.val_trials)
    if getattr(args, "test_split", False):
        if not policy.test_trials:
            raise ValueError("This checkpoint has no saved final test split. Supply --trial with the desired IDs.")
        trials = list(policy.test_trials)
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
    if args.video or getattr(args, "eval_out", None):
        from real_eval import recorded_review
        recorded_review(args, dataset, samples, predicted, reference, landings, metrics, seed, policy)
    return metrics


@contextmanager
def camera_commands(policy, camera_index, stream_url, keep_frames=False, *, clock=time.monotonic, on_decision=None):
    """Keep only the latest prediction. A blocked camera or model cannot block landing.
    on_decision(captured, decided, frame, jpeg, command) runs after each command is published (live window)."""
    observations = Queue(maxsize=1)
    updates = Queue(maxsize=1)
    stopped = Event()

    def publish(queue, value):
        try:
            queue.get_nowait()
        except Empty:
            pass
        queue.put_nowait(value)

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
                captured = clock()
                ok, frame = camera.read()
                if not ok:
                    raise OSError("Camera stopped returning frames")
                publish(observations, (captured, frame))
        except Exception as exc:
            publish(observations, (clock(), exc))
        finally:
            if camera is not None:
                camera.release()

    def predict():
        view_failed = False
        try:
            while not stopped.is_set():
                try:
                    captured, frame = observations.get(timeout=.1)
                except Empty:
                    continue
                if isinstance(frame, Exception):
                    raise frame
                command = policy.plan_frame(frame)[0]
                packet = (captured, tuple(float(value) for value in command))
                if keep_frames:
                    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if not ok:
                        raise OSError("Could not encode the camera observation")
                    packet += (jpeg.tobytes(),)
                publish(updates, packet)
                if on_decision is not None:
                    try:
                        on_decision(captured, clock(), frame, packet[2] if keep_frames else None, packet[1])
                    except Exception as exc:       # the live window must never stop the flight
                        if not view_failed:
                            print(f"Live view stopped updating: {exc}")
                            view_failed = True
        except Exception as exc:
            publish(updates, (clock(), exc))

    workers = [Thread(target=fn, daemon=True) for fn in (capture, predict)]
    for worker in workers:
        worker.start()
    try:
        yield updates, stopped
    finally:
        stopped.set()
        for worker in workers:
            worker.join(timeout=1)


def read_command(updates, timeout):
    packet = updates.get(timeout=timeout)
    command = packet[1]
    if isinstance(command, Exception):
        raise RuntimeError(f"Camera or policy failed: {command}") from command
    return packet


def drive(motion, updates, duration, rate, max_age, distance=None, evaluation=None, *, clock=time.monotonic):
    """Send at most one command per control tick and stop on stale observations."""
    started = clock()
    next_observation_after = started
    deadline = started + duration
    expires = started + max_age
    while True:
        now = clock()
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
            packet = read_command(updates, wait_until - now)
            captured, command = packet[:2]
        except Empty:
            continue
        now = clock()
        if now >= deadline:
            return
        if now >= expires or now - captured >= max_age:
            raise TimeoutError("Camera command expired")
        if captured < next_observation_after:
            continue
        if distance is None:
            motion.start_linear_motion(*command)
        else:
            crossing = distance.check(lambda: motion.start_linear_motion(*command))
            if crossing is not None:
                break
        next_observation_after = clock()
        if evaluation is not None:
            evaluation.sent(captured, next_observation_after, command, packet[2])
        expires = captured + max_age
        next_tick = min(now + 1.0 / rate, deadline, expires)
        time.sleep(max(0.0, next_tick - clock()))
    motion.stop()
    print(f"Forward displacement {crossing:.3f} m. Starting controlled landing.")
    return crossing


@contextmanager
def armed_flight(platform, motion, height, speed, event=None):
    try:
        platform.send_arming_request(True)
        time.sleep(1)
        motion.take_off(height, velocity=speed)
        time.sleep(3)
        yield
    finally:
        try:
            motion.land(velocity=speed)
            if event:
                event("landing_returned")
        except KeyboardInterrupt:      # a second Ctrl-C during the descent: cut the motors now
            print("Second Ctrl-C during landing: stopping the motors.")
            if event:
                event("landing_interrupted")
        finally:
            release_setpoints(motion)
            platform.send_arming_request(False)
            if event:
                event("disarm_requested")


def release_setpoints(motion):
    """MotionCommander streams hover setpoints from a non-daemon thread that only a completed land() stops.
    If landing was cut short, stop it here, or it keeps the program from exiting."""
    thread = getattr(motion, "_thread", None)
    if not isinstance(thread, Thread):      # land() finished (it clears _thread), or nothing was started
        return
    if thread.is_alive():
        thread._queue.put(thread.TERMINATE_EVENT)
        thread.join(timeout=1)
    motion._thread = None
    motion._is_flying = False
    try:
        motion._cf.commander.send_stop_setpoint()
    except Exception:
        pass


def next_run_dir(parent):
    """The first unused run_NN folder under parent, numbered after the highest existing one."""
    used = [int(p.name[4:]) for p in parent.glob("run_*") if p.is_dir() and p.name[4:].isdigit()]
    return parent / f"run_{max(used, default=0) + 1:02d}"


def live(args, policy):
    from live_view import LiveView
    recording = nullcontext(None)
    if getattr(args, "eval_out", None):
        from flight_log import FlightLog
        directory = next_run_dir(args.eval_out)
        print(f"Recording this flight to {directory}")
        recording = FlightLog(directory, args.model, args.land_after_m, policy.stats["crop_top"])
    try:
        with recording as evaluation, LiveView(view_config(args, policy)) as view:
            fly(args, policy, evaluation, view)
    finally:
        trace = getattr(policy, "trace", None)
        if trace and getattr(args, "eval_out", None):
            (directory / "policy_trace.jsonl").write_text("".join(json.dumps(r, default=float) + "\n" for r in trace))
            (directory / "policy_config.json").write_text(json.dumps(
                {k: getattr(args, k, None) for k in ("model", "rules", "cbf", "tracker", "color", "group")}))


def view_config(args, policy):
    """What the live window needs to know about this flight."""
    model = "rule" if args.model == "rule" else Path(args.model).parent.name
    rules = "" if args.model == "rule" else f"  rules {args.rules}"
    cbf = f"  CBF {args.cbf:.2f} m" if args.cbf is not None else "  no CBF"
    safe = getattr(policy, "policy", None)
    return dict(title=f"{model}{rules}{cbf}  drone {args.group}", color=args.color,
                crop_top=policy.stats["crop_top"], land_after_m=args.land_after_m,
                keep_out_m=safe.cbf.D if hasattr(safe, "cbf") else None)


def decision_view(view, policy):
    """camera_commands hook: hand each decision to the live window."""
    def show(captured, decided, frame, jpeg, command):
        if jpeg is None:                   # not recording: encode here (after the command went out)
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            jpeg = encoded.tobytes() if ok else None
        view.show(dict(jpeg=jpeg, command=command, latency_s=decided - captured,
                       record=getattr(policy, "latest", None)))
    return show


def fly(args, policy, evaluation, view=None):
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.positioning.motion_commander import MotionCommander
    from keyboard_control_IL import CONTROL_RATE_HZ, TAKEOFF_HEIGHT, VELOCITY, set_PID_controller

    # Use the same high-resolution host clock as the radio callbacks and FlightLog, including on Windows.
    with camera_commands(policy, args.camera, args.stream_url, keep_frames=evaluation is not None,
                         clock=time.perf_counter, on_decision=decision_view(view, policy) if view else None) \
            as (updates, stop_predictions):
        try:
            read_command(updates, 15)  # Open the camera and warm up inference on the ground.
        except Empty:
            raise TimeoutError("No camera prediction during setup") from None
        cflib.crtp.init_drivers()
        with SyncCrazyflie(f"radio://0/{args.group}/2M", cf=Crazyflie(rw_cache="./cache")) as scf:
            set_PID_controller(scf)
            motion = MotionCommander(scf)
            arming = getattr(scf.cf, "supervisor", scf.cf.platform)
            with position_log(scf.cf, args.land_after_m, CONTROL_RATE_HZ, args.frame_timeout,
                              observe_pose=evaluation.pose if evaluation else None,
                              observe_xy=getattr(policy, "observe_xy", None)) as distance:
                if distance is not None:
                    print(f"Controlled landing after {args.land_after_m:g} m forward.")
                input("Camera ready. Press Enter to take off. Ctrl-C lands during flight. ")
                if distance is not None:
                    distance.wait_ready()
                try:
                    captured = read_command(updates, args.frame_timeout)[0]
                except Empty:
                    raise TimeoutError("No fresh camera prediction before takeoff") from None
                if time.perf_counter() - captured >= args.frame_timeout:
                    raise TimeoutError("Camera prediction expired before takeoff")
                with armed_flight(arming, motion, TAKEOFF_HEIGHT, VELOCITY, evaluation.event if evaluation else None):
                    try:
                        if distance is not None:
                            origin_x = distance.begin()
                            if hasattr(policy, "begin"):
                                policy.begin()
                            if evaluation:
                                evaluation.begin(origin_x)
                        crossing = drive(motion, updates, args.seconds, CONTROL_RATE_HZ, args.frame_timeout,
                                         distance, evaluation, clock=time.perf_counter)
                        if evaluation:
                            evaluation.event("navigation_end", reason="distance" if crossing is not None else "time_limit",
                                             forward_m=crossing)
                    except (Exception, KeyboardInterrupt) as error:
                        if evaluation:
                            evaluation.event("navigation_end", reason=type(error).__name__, detail=str(error))
                        raise
                    finally:
                        stop_predictions.set()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    review = modes.add_parser("review", help="Play, scrub and step through an existing trajectory overview")
    review.add_argument("path", type=Path, help="A trial review directory or an overview MP4")
    review.add_argument("--frame", type=int, default=0, help="Starting frame index (zero-based)")
    offline = modes.add_parser("replay", help="Compare commands with the saved validation split")
    simulation = modes.add_parser("sim", help="Fly a rendered obstacle course in headless MuJoCo")
    flight = modes.add_parser("live", help="Run the camera and Crazyflie control loop")
    for mode in (offline, simulation, flight):
        if mode is not flight:             # live takes --model (pole-flow checkpoint or rule)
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
    selection = offline.add_mutually_exclusive_group()
    selection.add_argument("--trial", type=int, nargs="+", help="Trial IDs (default: saved validation split)")
    selection.add_argument("--test-split", action="store_true", help="Replay the checkpoint's held-out test flights")
    offline.add_argument("--batch-size", type=int, default=64)
    offline.add_argument("--seed", type=int, help="Sampler seed (default: saved training seed)")
    offline.add_argument("--video", action="store_true", help="Show camera, measured path and steering vectors in MP4s")
    offline.add_argument("--eval-out", type=Path, help="New directory for replay decision logs and trajectory review")
    flight.add_argument("--eval-out", type=Path, default=DEFAULT_FLIGHT_LOGS,
                        help="Parent directory for flight logs; each flight is saved to the next free run_NN "
                             "inside it (default runs/real/pole-flow)")
    from simulation import APPEARANCES, LAYOUTS
    simulation.add_argument("--layout", nargs="+", choices=LAYOUTS, default=list(LAYOUTS))
    simulation.add_argument("--appearance", choices=APPEARANCES, default="nominal",
                            help="Rendering conditions for the same course geometry")
    simulation.add_argument("--realism", choices=("nominal", "calibrated"), default="nominal",
                            help="calibrated: fisheye, prop guards, colours, delay and noise fitted to the real flights")
    simulation.add_argument("--calibration", type=Path, default=Path(__file__).resolve().parent / "sim_calibration",
                            help="Folder written by `python sim_calibration.py fit`")
    simulation.add_argument("--noise", choices=("fixed", "fresh"), default="fresh",
                            help="fixed: one sampler noise draw per flight, so the same view gives the same command")
    simulation.add_argument("--smoothing", type=float,
                            help="Share of the previous command kept each frame (0 disables; 0.7 is about 0.14 s). "
                                 "Default 0.7 for one-command models, 0 for plan models")
    simulation.add_argument("--execute-steps", type=int,
                            help="Plan models: commands used from each plan before re-planning (default 4)")
    simulation.add_argument("--samples", type=int, default=1,
                            help="Plans sampled per model call; >1 flies the most decisive plan on the side most "
                                 "samples choose and keeps that side while samples back it (default 1)")
    simulation.add_argument("--skip-steps", type=int, default=1,
                            help="Plan models: leading plan steps dropped to cover camera-to-command delay "
                                 "(default 1, i.e. 50 ms at 20 Hz)")
    simulation.add_argument("--episodes", type=int, default=3, help="Policy noise seeds per layout")
    simulation.add_argument("--seed", type=int, default=0)
    simulation.add_argument("--seconds", type=float, default=DEFAULT_NAVIGATION_SECONDS,
                            help=f"Navigation time limit in seconds (default {DEFAULT_NAVIGATION_SECONDS})")
    simulation.add_argument("--video", action="store_true", help="Record the first seed of each layout")
    simulation.add_argument("--video-dir", type=Path, help="Output directory for simulation videos")
    simulation.add_argument("--results", type=Path, help="Save per-episode JSON results")
    from pole_flow import add_policy_flags
    add_policy_flags(flight)
    flight.add_argument("--color", default="red", help="Pole colour for the masks (default red)")
    source = flight.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--stream-url", help="Raw 640x480 multipart MJPEG receiver URL")
    flight.add_argument("--group", type=int, required=True, help="Crazyflie radio channel")
    flight.add_argument("--seconds", type=float, default=DEFAULT_NAVIGATION_SECONDS,
                        help=f"Time limit after the takeoff hover (default {DEFAULT_NAVIGATION_SECONDS} seconds)")
    flight.add_argument("--frame-timeout", type=float, default=0.5, help="Maximum command age in seconds")
    args = parser.parse_args(argv)
    if args.mode == "review":
        from real_eval import review_video
        return review_video(args.path, args.frame)
    if args.land_after_m is not None and (not math.isfinite(args.land_after_m) or args.land_after_m <= 0):
        parser.error("--land-after-m must be a finite positive distance in meters")
    if args.mode == "live" and not all(math.isfinite(v) and v > 0 for v in (args.seconds, args.frame_timeout)):
        parser.error("flight duration and frame timeout must be finite and positive")
    if args.mode == "replay" and args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.mode == "sim" and (args.episodes < 1 or not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("simulation episodes and duration must be positive")
    if args.mode == "live":
        from pole_flow import LivePoleFlow, build_pole_policy, pole_policy_problem
        from pole_features import DEMO_RATE_HZ
        if problem := pole_policy_problem(args.model, args.rules, args.cbf):
            parser.error(problem)
        inner, _ = build_pole_policy(args.model, args.rules, args.cbf, args.color, args.tracker, device=args.device)
        policy = LivePoleFlow(inner, rate=DEMO_RATE_HZ)   # policy steps at the rate it was trained on
        try:
            live(args, policy)
        except KeyboardInterrupt:
            print("Flight interrupted by the operator.")
        exit_when_done()
        return
    policy = FlowMatchingPolicy.from_checkpoint(args.checkpoint, args.device)
    if args.mode == "sim":
        planned = policy.model.horizon > 1
        if args.execute_steps is None and planned:
            args.execute_steps = 4
        if args.smoothing is None:   # smoothing would blunt a chosen dodge and can blend two sides
            args.smoothing = 0.0 if planned or args.samples > 1 else 0.7
        if not 0 <= args.smoothing < 1:
            parser.error("--smoothing must be in [0, 1)")
        if args.execute_steps is not None and not planned:
            parser.error("--execute-steps needs a checkpoint trained with --horizon > 1")
        try:
            policy = SteadyPolicy(policy, args.smoothing, args.noise, execute=args.execute_steps,
                                  skip=args.skip_steps if planned else 0, samples=args.samples)
        except ValueError as error:
            parser.error(str(error))
    if args.mode == "replay":
        replay(args, policy)
    else:
        from simulation import run_simulation
        run_simulation(args, policy)


def exit_when_done(grace_s=2.0):
    """Logs are written and the drone is disarmed by now. If a library thread (radio, camera, setpoints) is
    still alive, give it a moment and then exit anyway instead of hanging the terminal."""
    import os
    import sys
    import threading
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        alive = [t for t in threading.enumerate() if t is not threading.main_thread() and not t.daemon and t.is_alive()]
        if not alive:
            return
        time.sleep(0.1)
    print(f"Exiting despite {len(alive)} running background thread(s): {', '.join(t.name for t in alive)}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
