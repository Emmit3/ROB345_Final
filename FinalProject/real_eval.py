"""Review a policy decision alongside its real camera image and measured trajectory."""

import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from dataloader import ACTION_KEYS, recorded_rgb
from policy import action_errors


MIN_HEADING_SPEED = .01  # Direction is poorly defined near a standstill, in m/s.


def heading_gap(a, b):
    if a is None or b is None or min(math.hypot(*a[:2]), math.hypot(*b[:2])) < MIN_HEADING_SPEED:
        return None
    cross = a[0] * b[1] - a[1] * b[0]
    dot = a[0] * b[0] + a[1] * b[1]
    return math.degrees(math.atan2(abs(cross), dot))


def add_motion(row, velocity_world, yaw_deg):
    """Express estimator velocity in the same horizontal, body-fixed frame as both commands."""
    row["velocity_world_mps"] = list(velocity_world) if valid_xy(velocity_world) else None
    row["yaw_deg"] = yaw_deg if yaw_deg is not None and math.isfinite(yaw_deg) else None
    measured = None
    if row["velocity_world_mps"] is not None and row["yaw_deg"] is not None:
        vx, vy = row["velocity_world_mps"]
        angle = math.radians(yaw_deg)
        c, s = math.cos(angle), math.sin(angle)
        measured = [c * vx + s * vy, -s * vx + c * vy]
    row["measured_body_velocity_mps"] = measured
    row["policy_to_pilot_deg"] = heading_gap(row["policy_action"], row.get("pilot_action"))
    row["policy_to_motion_deg"] = heading_gap(row["policy_action"], measured)


def json_lines(path, rows):
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)


def write_summary(directory, summary):
    temporary = directory / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(directory / "summary.json")


def checkpoint_info(path):
    path = Path(path)
    return {"checkpoint": path.as_posix(), "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def recorded_review(args, dataset, samples, predicted, reference, landings, metrics, seed, policy):
    out = getattr(args, "eval_out", None)
    if out:
        out.mkdir(parents=True, exist_ok=False)
    summary = dict(mode="recorded_replay", **checkpoint_info(args.checkpoint), seed=seed, crop_top=dataset.crop_top,
                   dataset=dataset.data_dir.name, minimum_heading_speed_mps=MIN_HEADING_SPEED,
                   action_keys=ACTION_KEYS, position_keys=["x", "y", "z"], land_after_m=args.land_after_m,
                   metrics=metrics, trials={})
    straight = predicted.new_tensor([.2, 0, 0, 0]).expand_as(predicted)
    summary["constant_forward_0.2_mps"] = action_errors(straight, reference)
    indices = [[] for _ in dataset.trials]
    for j, (t, i) in enumerate(samples):
        indices[t].append((i, j))
    extra_noise = torch.Generator().manual_seed(seed)
    for t, trial in enumerate(dataset.trials):
        source = trial["trial_dir"]
        if out:
            directory = out / source.name
            directory.mkdir()
            video_name = "decisions.mp4"
        else:
            from analyze_il_data import labeled_video_dir
            directory = labeled_video_dir(source)
            directory.mkdir(parents=True, exist_ok=True)
            run = args.checkpoint.resolve().parent.name
            suffix = "" if args.land_after_m is None else f"-land-{args.land_after_m:g}m"
            video_name = f"policy_vs_pilot-{run}-{args.checkpoint.stem}-seed{seed}{suffix}.mp4"
        log = trial["data_log"]
        event = landings.get(t)
        commands = {i: predicted[j].tolist() for i, j in indices[t]}
        scored = set(commands)
        # Review idle frames and short end-of-trial windows too, without changing benchmark samples or noise.
        end = event["frame_index"] if event is not None else len(log)
        extra = [i for i in range(end) if i not in scored]
        for start in range(0, len(extra), args.batch_size):
            batch = extra[start:start + args.batch_size]
            images = torch.stack([dataset.transform(recorded_rgb(trial, log[i])) for i in batch])
            actions = policy.plan_observations(images, extra_noise)[:, 0].tolist()
            commands.update(zip(batch, actions, strict=True))
        rows = []
        for i, entry in enumerate(log):
            past = event is not None and i >= event["frame_index"]
            state = entry["state"]
            row = dict(frame_index=i, t_s=entry["timestamp"] - log[0]["timestamp"],
                       source_timestamp_s=entry["timestamp"], image_path=entry["image_path"],
                       position_m=[state[axis] for axis in ("x", "y", "z")],
                       pilot_action=entry["action"], policy_action=commands.get(i), scored=i in scored,
                       phase="after_handoff" if past else "steering")
            add_motion(row, [state.get("vx"), state.get("vy")], state.get("yaw"))
            rows.append(row)
        if out:
            json_lines(directory / "decisions.jsonl", rows)
        j = [j for _, j in indices[t]]
        summary["trials"][source.name] = dict(source=source.name, recorded_frames=len(rows),
                                              handoff=event, metrics=action_errors(predicted[j], reference[j]))
        if args.video:
            def read_image(row):
                image = cv2.imread(str(source / row["image_path"]))
                if image is None:
                    raise OSError(f"Cannot read {source / row['image_path']}")
                return image[trial["extra_crop"]:]

            render_review(directory / video_name, rows, read_image, source.name, rows[0]["position_m"],
                          args.land_after_m, live=False)
            print(f"Trajectory overview: {directory / video_name}")
    if out:
        write_summary(out, summary)
        print(f"Recorded-flight decisions: {out}")
    return summary


_TEXT = (232, 233, 230)
_MUTED = (172, 177, 173)
_PILOT = (80, 170, 255)
_POLICY = (185, 225, 82)
_MOTION = (255, 178, 197)


def label(canvas, words, xy, size=.53, color=_TEXT):
    cv2.putText(canvas, words, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def valid_xy(point):
    return point is not None and len(point) >= 2 and all(v is not None and math.isfinite(v) for v in point[:2])


def trajectory_panel(rows, origin, target):
    # Estimator x increases forward (screen up), y increases left. Both axes use the same scale.
    panel = np.full((342, 368, 3), (35, 39, 36), np.uint8)
    points = [row["position_m"] for row in rows]
    if not valid_xy(origin):
        return panel, [None] * len(rows), None
    delta = [(p[0] - origin[0], p[1] - origin[1]) if valid_xy(p) else None for p in points]
    bounds = [(0, 0), *(p for p in delta if p is not None)]
    if target is not None:
        bounds.append((target, 0))
    xs, ys = zip(*bounds)
    scale = min(262 / max(.8, max(xs) - min(xs)), 310 / max(.8, max(ys) - min(ys)))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    def project(x, y):
        return round(184 - (y - cy) * scale), round(165 - (x - cx) * scale)

    if target is not None:
        v = project(target, 0)[1]
        cv2.line(panel, (10, v), (358, v), (100, 123, 168), 1)
        label(panel, f"{target:g} m handoff", (15, max(17, v - 5)), .43, (141, 173, 212))
    pixels = [project(*p) if p is not None else None for p in delta]
    for a, b in zip(pixels, pixels[1:]):
        if a is not None and b is not None:
            cv2.line(panel, a, b, (82, 94, 87), 2, cv2.LINE_AA)
    cv2.circle(panel, project(0, 0), 4, _TEXT, 1, cv2.LINE_AA)
    cv2.line(panel, (15, 316), (15 + round(.5 * scale), 316), _MUTED, 2)
    label(panel, "0.5 m", (15, 336), .41, _MUTED)
    label(panel, "+x up   +y left", (228, 333), .45, _MUTED)
    return panel, pixels, scale


def draw_vectors(canvas, center, row, scale, yaw_deg=0):
    # Rotate from the body compass into the estimator map for arrows anchored on the real path.
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    for key, color, width in (("measured_body_velocity_mps", _MOTION, 7),
                              ("pilot_action", _PILOT, 5), ("policy_action", _POLICY, 3)):
        vector = row.get(key)
        if vector is None:
            continue
        forward, left = vector[:2]
        dx = -scale * (s * forward + c * left)
        dy = -scale * (c * forward - s * left)
        length = math.hypot(dx, dy)
        if length >= 2:
            tip = center[0] + round(dx), center[1] + round(dy)
            cv2.arrowedLine(canvas, center, tip, color, width, cv2.LINE_AA, tipLength=min(.45, 10 / length))
    cv2.circle(canvas, center, 3, _TEXT, -1, cv2.LINE_AA)


def direction_panel(canvas, row, ring_speed, live):
    cv2.rectangle(canvas, (12, 462), (1028, 658), (34, 40, 36), -1)
    center, radius = (121, 562), 65
    axis = (87, 97, 88)
    cv2.circle(canvas, center, radius, axis, 1, cv2.LINE_AA)
    cv2.line(canvas, (56, 562), (186, 562), axis)
    cv2.line(canvas, (121, 497), (121, 627), axis)
    label(canvas, "FWD", (106, 487), .45, _MUTED)
    label(canvas, "BACK", (102, 647), .45, _MUTED)
    label(canvas, "L", (39, 568), .44, _MUTED)
    label(canvas, "R", (194, 568), .44, _MUTED)
    draw_vectors(canvas, center, row, radius / ring_speed)

    for title, x in (("Velocity (m/s)", 232), ("Forward", 437), ("Left", 541), ("Speed", 650)):
        label(canvas, title, (x, 495), .49, _MUTED)
    vectors = [("Policy sent" if live else "Policy proposed", row["policy_action"], _POLICY)]
    if not live:
        vectors.append(("Pilot command", row["pilot_action"], _PILOT))
    vectors.append(("Measured motion", row["measured_body_velocity_mps"], _MOTION))
    for i, (name, vector, color) in enumerate(vectors):
        y = 532 + 41 * i
        cv2.line(canvas, (232, y - 6), (247, y - 6), color, 3, cv2.LINE_AA)
        label(canvas, name, (256, y), .55, color)
        values = ("--", "--", "--") if vector is None else (
            f"{vector[0]:+.3f}", f"{vector[1]:+.3f}", f"{math.hypot(*vector[:2]):.3f}")
        for value, x in zip(values, (437, 541, 650)):
            label(canvas, value, (x, y), .55)
    cv2.line(canvas, (751, 478), (751, 642), axis, 1)
    label(canvas, "Angle from policy", (773, 495), .53, _MUTED)
    gaps = [] if live else [("To pilot", row["policy_to_pilot_deg"])]
    gaps.append(("To motion", row["policy_to_motion_deg"]))
    for i, (name, gap) in enumerate(gaps):
        y = 532 + 41 * i
        label(canvas, name, (773, y), .52)
        label(canvas, "--" if gap is None else f"{gap:.0f} deg", (910, y), .54)
    label(canvas, f"Ring = {ring_speed:.1f} m/s", (773, 633), .46, _MUTED)


def render_review(path, rows, read_image, title, origin, target, *, live):
    """One encoded frame per observation. Exact acquisition times live in the decision log."""
    if not rows:
        return
    duration = rows[-1]["t_s"] - rows[0]["t_s"]
    fps = (len(rows) - 1) / duration if duration > 0 else 20
    temporary = path.with_suffix(".partial.mp4")
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1040, 672))
    if not writer.isOpened():
        raise OSError(f"Cannot open video writer for {path}")
    trail, pixels, map_scale = trajectory_panel(rows, origin, target)
    max_speed = max((math.hypot(*v[:2]) for r in rows for v in
                     (r.get("policy_action"), r.get("pilot_action"), r.get("measured_body_velocity_mps"))
                     if v is not None), default=0)
    ring_speed = max(.2, math.ceil(max_speed * 10 - 1e-6) / 10)
    try:
        for i, row in enumerate(rows):
            canvas = np.full((672, 1040, 3), (24, 28, 25), np.uint8)
            image = read_image(row)
            if image is None:
                label(canvas, "Camera frame unavailable", (135, 235), .65)
            else:
                h, w = image.shape[:2]
                size = min(640 / w, 368 / h)
                w, h = max(1, round(w * size)), max(1, round(h * size))
                x, y = 12 + (640 - w) // 2, 56 + (368 - h) // 2
                canvas[y:y+h, x:x+w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            label(canvas, "Live policy flight" if live else f"Recorded pilot flight  /  {title}", (16, 34), .73)
            label(canvas, "Measured trajectory", (665, 34), .66)
            label(canvas, "1 s vectors", (920, 34), .43, _MUTED)
            phase = "Distance handoff  /  pilot footage continues" if row["phase"] == "after_handoff" else "Steering"
            label(canvas, f"Frame {row['frame_index']}    {row['t_s']:.2f} s    |    {phase}", (16, 449), .57)
            if i and pixels[i-1] is not None and pixels[i] is not None:
                cv2.line(trail, pixels[i-1], pixels[i], _MOTION, 2, cv2.LINE_AA)
            map_view = canvas[56:398, 660:1028]
            map_view[:] = trail
            if pixels[i] is not None:
                if row["yaw_deg"] is not None:
                    draw_vectors(map_view, pixels[i], row, map_scale, row["yaw_deg"])
                else:
                    cv2.circle(map_view, pixels[i], 4, _TEXT, -1, cv2.LINE_AA)
            pos = row["position_m"]
            if valid_xy(pos) and valid_xy(origin):
                label(canvas, f"Forward {pos[0]-origin[0]:+.2f} m    Left {pos[1]-origin[1]:+.2f} m", (666, 424))
            if pos and pos[2] is not None:
                label(canvas, f"Altitude {pos[2]:.2f} m", (666, 451))
            direction_panel(canvas, row, ring_speed, live)
            writer.write(canvas)
    except BaseException:
        writer.release()
        temporary.unlink(missing_ok=True)
        raise
    writer.release()
    temporary.replace(path)


def review_video(path, first=0):
    """Inspect a finished overview by original frame index, using logged timing when available."""
    path = path / "decisions.mp4" if path.is_dir() else path
    video = cv2.VideoCapture(str(path))
    window = f"Trajectory review - {path.parent.name}  |  Space play/pause  |  A/D step  |  Q close"
    opened = False
    try:
        if not video.isOpened():
            raise OSError(f"Cannot open overview {path}")
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 0 <= first < count:
            raise ValueError(f"Choose a frame between 0 and {count - 1}")
        fps = video.get(cv2.CAP_PROP_FPS)
        times = [i / (fps if fps > 0 else 20) for i in range(count)]
        log = path.with_suffix(".jsonl")
        if log.is_file():
            times = [json.loads(line)["t_s"] for line in log.read_text(encoding="utf-8").splitlines()]
            if (len(times) != count or not all(math.isfinite(t) for t in times)
                    or any(b < a for a, b in zip(times, times[1:]))):
                raise ValueError(f"Video frames and timestamps do not match in {log}")
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        opened = True
        cv2.resizeWindow(window, int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if count > 1:
            cv2.createTrackbar("Frame", window, first, count - 1, lambda frame: None)
        shown, playing = -1, False
        while True:
            index = cv2.getTrackbarPos("Frame", window) if count > 1 else 0
            interval = times[index + 1] - times[index] if index + 1 < count else 0
            if index != shown:
                if index != shown + 1:
                    video.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = video.read()
                if not ok:
                    raise OSError(f"Could not decode frame {index} in {path}")
                cv2.imshow(window, frame)
                shown = index
                due = time.perf_counter() + interval
            key = cv2.waitKeyEx(10 if playing else 40)
            if key in (27, ord("q"), ord("Q")):
                break
            try:
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break  # Some HighGUI backends remove the handle immediately on close.
            step = 0
            if key == ord(" "):
                playing = not playing
                due = time.perf_counter() + interval
                if playing and shown == count - 1 and count > 1:
                    cv2.setTrackbarPos("Frame", window, 0)
            elif key in (ord("a"), ord("A"), 2424832, 65361, 63234):
                step, playing = -1, False
            elif key in (ord("d"), ord("D"), 2555904, 65363, 63235):
                step, playing = 1, False
            elif playing and time.perf_counter() >= due:
                playing = shown + 1 < count
                step = int(playing)
            if step and count > 1 and cv2.getTrackbarPos("Frame", window) == shown:
                cv2.setTrackbarPos("Frame", window, min(count - 1, max(0, shown + step)))
    finally:
        video.release()
        if opened:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass  # The user already closed the native window.
