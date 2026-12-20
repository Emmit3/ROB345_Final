"""Record commands accepted by MotionCommander and the observations that produced them."""

import math
import sys
import time
from bisect import bisect_right
from pathlib import Path
from queue import Full, Queue
from threading import Thread

import cv2

from dataloader import ACTION_KEYS
from real_eval import MIN_HEADING_SPEED, add_motion, checkpoint_info, json_lines, render_review, write_summary


class FlightLog:
    def __init__(self, directory, checkpoint, target, crop_top):
        self.directory = directory
        # `rule` (player.py live --model rule) flies without a checkpoint file to hash
        self.checkpoint = checkpoint_info(checkpoint) if Path(checkpoint).is_file() else \
            {"checkpoint": str(checkpoint), "checkpoint_sha256": None}
        self.target = target
        self.crop_top = crop_top
        self.poses = []
        self.events = []
        self.rows = []
        self.origin = None
        self.pending = Queue(maxsize=32)
        self.writer_error = None

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "frames").mkdir()
        self.start = time.perf_counter()
        self.worker = Thread(target=self._write_frames, daemon=True)
        self.worker.start()
        return self

    def _write_frames(self):
        while True:
            item = self.pending.get()
            if item is None:
                return
            name, jpeg = item
            try:
                (self.directory / name).write_bytes(jpeg)
            except OSError as error:
                self.writer_error = error

    def pose(self, host_time, radio_ms, xyz, velocity_world, yaw_deg):
        self.poses.append(dict(t_s=host_time - self.start, radio_timestamp_ms=radio_ms,
                               position_m=[v if math.isfinite(v) else None for v in xyz],
                               velocity_world_mps=[v if math.isfinite(v) else None for v in velocity_world],
                               yaw_deg=yaw_deg if math.isfinite(yaw_deg) else None))

    def event(self, name, **fields):
        self.events.append(dict(event=name, t_s=time.perf_counter() - self.start, **fields))

    def begin(self, x):
        self.event("navigation_start", origin_x_m=x)
        self.origin = [x, *(self.poses[-1]["position_m"][1:] if self.poses else [None, None])]

    def sent(self, captured, sent, command, jpeg):
        index = len(self.rows)
        row = dict(frame_index=index, t_s=captured - self.start, sent_s=sent - self.start,
                   capture_to_dispatch_s=sent - captured, policy_action=list(command), phase="steering",
                   image_path=None)
        self.rows.append(row)
        if self.writer_error:
            raise OSError("Could not persist live camera evidence") from self.writer_error
        name = f"frames/frame_{index:06d}.jpg"
        try:
            self.pending.put_nowait((name, jpeg))
        except Full as error:
            raise RuntimeError("Live camera recording fell behind") from error
        row["image_path"] = name

    def finish(self, error):
        self.pending.put(None)
        self.worker.join()
        poses = sorted(self.poses, key=lambda p: p["t_s"])
        times = [p["t_s"] for p in poses]
        for row in self.rows:
            # A pose received later than the camera observation cannot explain that decision.
            i = bisect_right(times, row["t_s"]) - 1
            row["position_m"] = poses[i]["position_m"] if i >= 0 else None
            row["pose_age_s"] = row["t_s"] - times[i] if i >= 0 else None
            add_motion(row, poses[i]["velocity_world_mps"] if i >= 0 else None,
                       poses[i]["yaw_deg"] if i >= 0 else None)
            if row["image_path"] and not (self.directory / row["image_path"]).is_file():
                row["image_path"] = None
        json_lines(self.directory / "decisions.jsonl", self.rows)
        json_lines(self.directory / "telemetry.jsonl", poses)
        json_lines(self.directory / "events.jsonl", self.events)
        summary = dict(mode="live_closed_loop", **self.checkpoint, action_keys=ACTION_KEYS,
                       position_keys=["x", "y", "z"], land_after_m=self.target, crop_top=self.crop_top,
                       minimum_heading_speed_mps=MIN_HEADING_SPEED,
                       navigation_origin_m=self.origin, decisions=len(self.rows), pose_samples=len(poses),
                       missing_camera_frames=sum(r["image_path"] is None for r in self.rows),
                       navigation_end=next((e for e in self.events if e["event"] == "navigation_end"), None),
                       landing_call_returned=any(e["event"] == "landing_returned" for e in self.events),
                       disarm_request_returned=any(e["event"] == "disarm_requested" for e in self.events),
                       error=f"{type(error).__name__}: {error}" if error is not None else None,
                       recording_error=str(self.writer_error) if self.writer_error else None)
        write_summary(self.directory, summary)

        def read_image(row):
            if not row["image_path"]:
                return None
            image = cv2.imread(str(self.directory / row["image_path"]))
            return image[self.crop_top:] if image is not None else None

        render_review(self.directory / "decisions.mp4", self.rows, read_image, "", self.origin, self.target, live=True)
        if self.writer_error:
            raise OSError("Live camera recording failed") from self.writer_error

    def __exit__(self, exc_type, exc, traceback):
        # Flight and radio contexts have already landed, disarmed and stopped their logs.
        try:
            self.finish(exc)
        except Exception as error:
            if exc is None:
                raise
            print(f"Flight report also failed: {error}", file=sys.stderr)
