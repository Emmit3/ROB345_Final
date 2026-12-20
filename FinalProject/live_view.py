"""Live decision window for `player.py live`.

The window runs in its own process, fed over its stdin, so it can never stall the flight: the flight side
only drops each decision into a two-slot queue (skipping it when the queue is full), and a writer thread
does the rest. Dragging, freezing or closing the window leaves the control loop alone. When the flight
ends the window keeps its last frame until you close it.

Per policy step it shows:
  camera  the frame with the pole mask tinted and the crop line; arrows for the rule/model request
          (grey, only drawn when a CBF can change it) and the command actually sent (green)
  map     top-down, forward up and left to the left: the path, each tracked pole with its CBF keep-out
          circle (the drone's centre must stay outside it; red once it is inside), the landing line
  status  phase, rule mode and side, request -> sent, what the CBF did, camera-to-command latency
"""

import pickle
import struct
import subprocess
import sys
import traceback
from pathlib import Path
from queue import Full, Queue
from threading import Event, Thread

import cv2
import numpy as np

from augmentation.augment import POLE_COLORS, pole_mask_hsv

W, H = 1040, 640
CAM_W, CAM_H = 640, 480
MAP_W = W - CAM_W
CAMERA_ARROW_PX = 400        # px per m/s on the camera: 0.2 m/s -> 80 px
MAP_ARROW_PX = 250           # px per m/s on the map
MAP_BEHIND_M = 0.3           # map shows this much behind the navigation start

# BGR
BG, PANEL = (24, 28, 25), (34, 39, 35)
TEXT, MUTED, FAINT = (232, 236, 232), (140, 150, 142), (62, 70, 64)
REQUEST, SENT = (205, 205, 205), (110, 215, 80)
WARN, DANGER = (40, 180, 245), (60, 60, 230)
MASK, POLE, LAND, TRAIL = (220, 60, 220), (230, 180, 80), (60, 150, 240), (220, 170, 200)
FONT = cv2.FONT_HERSHEY_SIMPLEX

MODES = {"dodge": "dodge", "commit": "holding the dodge", "return": "returning to centre",
         "hold-off": "waiting: pole on the return side", "straight": "straight"}


# ---------------------------------------------------------------------------------------------------------
# Pipe framing: a 4-byte length, then a pickle. The viewer only ever talks to the flight that started it.
# ---------------------------------------------------------------------------------------------------------

def write_message(stream, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("<I", len(data)) + data)
    stream.flush()


def read_message(stream):
    """The next object; EOFError once the other side has closed the pipe."""
    size = struct.unpack("<I", _read_exact(stream, 4))[0]
    return pickle.loads(_read_exact(stream, size))


def _read_exact(stream, size):
    chunks = []
    while size:
        chunk = stream.read(size)
        if not chunk:
            raise EOFError("live view pipe closed")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


# ---------------------------------------------------------------------------------------------------------
# Flight side
# ---------------------------------------------------------------------------------------------------------

class LiveView:
    """Starts the viewer process. show() never blocks or raises; a viewer that dies or never starts is ignored.

    config: title, color (pole mask preset), crop_top, land_after_m, keep_out_m (CBF base keep-out radius,
    pole + guard + clearance, or None without a CBF).
    snapshot: jpeg (camera frame), command (vx, vy, vz, yaw_rate sent), latency_s (camera capture to
    command), record (LivePoleFlow.latest, or None before the first policy step)."""

    def __init__(self, config):
        self._queue = Queue(maxsize=2)
        self._process = self._writer = None
        try:
            self._process = subprocess.Popen([sys.executable, str(Path(__file__).resolve())], stdin=subprocess.PIPE)
        except OSError as exc:
            print(f"Live view unavailable ({exc}); flying without it.")
            return
        self._queue.put(config)
        self._writer = Thread(target=self._write, name="live-view-writer", daemon=True)
        self._writer.start()

    def _write(self):
        try:
            while True:
                item = self._queue.get()
                write_message(self._process.stdin, item)
                if item is None:
                    return
        except (OSError, ValueError):      # the window was closed: stop feeding it
            pass

    def show(self, snapshot):
        if self._writer is None:
            return
        try:
            self._queue.put_nowait(snapshot)
        except Full:                       # the window is behind: skip this decision
            pass

    def close(self):
        """Tell the viewer the flight is over. Its window stays open until the user closes it."""
        if self._process is None:
            return
        try:
            self._queue.put(None, timeout=0.5)
        except Full:
            pass
        self._writer.join(timeout=1)
        try:
            self._process.stdin.close()
        except OSError:
            pass
        self._process = self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------------------------------------
# Drawing (pure: one snapshot in, one image out; `state` carries the path between frames)
# ---------------------------------------------------------------------------------------------------------

def draw(snapshot, config, state):
    canvas = np.full((H, W, 3), BG, np.uint8)
    record = snapshot.get("record") or {}
    cbf = record.get("cbf") or {}
    command = snapshot.get("command") or record.get("cmd") or (0.0, 0.0)
    sent = (float(command[0]), float(command[1]))
    request = tuple(cbf["ref"]) if cbf.get("ref") else sent      # without a CBF the request is what is sent
    _camera(canvas, snapshot.get("jpeg"), config, request, sent, filtered=bool(cbf))
    _map(canvas, record, cbf, config, state, request, sent)
    _status(canvas, record, cbf, config, request, sent, snapshot.get("latency_s"))
    return canvas


def _text(img, s, org, scale=0.55, color=TEXT, thickness=1):
    cv2.putText(img, s, org, FONT, scale, color, thickness, cv2.LINE_AA)


def _arrow(img, base, velocity, px_per_mps, color, thickness):
    """velocity (forward, left) in m/s, drawn forward = up, left = left."""
    tip = (int(round(base[0] - velocity[1] * px_per_mps)), int(round(base[1] - velocity[0] * px_per_mps)))
    if abs(tip[0] - base[0]) + abs(tip[1] - base[1]) < 4:
        cv2.circle(img, base, thickness + 2, color, -1, cv2.LINE_AA)
    else:
        cv2.arrowedLine(img, base, tip, color, thickness, cv2.LINE_AA, tipLength=0.22)


def _camera(canvas, jpeg, config, request, sent, filtered):
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
    if frame is None:
        _text(canvas, "Waiting for the camera", (200, 240), 0.7, MUTED)
        return
    if frame.shape[:2] != (CAM_H, CAM_W):
        frame = cv2.resize(frame, (CAM_W, CAM_H))
    top = int(config.get("crop_top") or 0)
    color = config.get("color")
    if color in POLE_COLORS:
        region = frame[top:]
        mask = pole_mask_hsv(region, color) > 0
        region[mask] = (0.5 * np.array(MASK) + 0.5 * region[mask]).astype(np.uint8)
    frame[:top] = (frame[:top] * 0.5).astype(np.uint8)          # above the crop: the policy never sees it
    cv2.line(frame, (0, top), (CAM_W, top), MUTED, 1, cv2.LINE_AA)
    canvas[:CAM_H, :CAM_W] = frame
    base = (CAM_W // 2, CAM_H - 34)
    cv2.circle(canvas, base, int(0.2 * CAMERA_ARROW_PX), FAINT, 1, cv2.LINE_AA)   # 0.2 m/s ring
    if filtered:
        _arrow(canvas, base, request, CAMERA_ARROW_PX, REQUEST, 2)
    _arrow(canvas, base, sent, CAMERA_ARROW_PX, SENT, 4)
    if filtered:
        _text(canvas, "request", (12, CAM_H - 36), 0.5, REQUEST)
    _text(canvas, "sent", (12, CAM_H - 14), 0.5, SENT)
    _text(canvas, "ring 0.2 m/s", (CAM_W - 118, CAM_H - 14), 0.45, MUTED)


def _map(canvas, record, cbf, config, state, request, sent):
    panel = canvas[:CAM_H, CAM_W:]
    panel[:] = PANEL
    land = float(config.get("land_after_m") or 3.05)
    scale = (CAM_H - 40) / (land + MAP_BEHIND_M + 0.2)
    cx = MAP_W // 2

    def px(x, y):
        return int(round(cx - y * scale)), int(round(CAM_H - 20 - (x + MAP_BEHIND_M) * scale))

    for k in range(int(land / 0.5) + 2):                     # 0.5 m grid
        x = 0.5 * k
        _, row = px(x, 0)
        cv2.line(panel, (0, row), (MAP_W, row), FAINT, 1)
        _text(panel, f"{x:.1f}", (4, row - 3), 0.38, MUTED)
    cv2.line(panel, px(-MAP_BEHIND_M, 0), px(land + 0.2, 0), FAINT, 1)
    land_row = px(land, 0)[1]
    cv2.line(panel, (0, land_row), (MAP_W, land_row), LAND, 1, cv2.LINE_AA)
    _text(panel, f"land {land:g} m", (MAP_W - 92, land_row - 5), 0.42, LAND)

    pos = record.get("pos")
    if record.get("phase") != "navigating" or pos is None:
        state["trail"] = []
        _text(panel, "Map starts when navigation begins", (40, CAM_H // 2), 0.5, MUTED)
        return
    trail = state.setdefault("trail", [])
    here = (float(pos[0]), float(pos[1]))
    if not trail or trail[-1] != here:
        trail.append(here)
    if len(trail) > 1:
        cv2.polylines(panel, [np.array([px(x, y) for x, y in trail], np.int32)], False, TRAIL, 2, cv2.LINE_AA)

    keep_out = config.get("keep_out_m")
    margins = cbf.get("margins") or []
    for i, pole in enumerate(cbf.get("poles") or []):
        centre = px(*pole)
        cv2.circle(panel, centre, 4, POLE, -1, cv2.LINE_AA)
        if keep_out is not None:
            radius = keep_out + (margins[i] if i < len(margins) else 0.0)
            inside = np.hypot(pole[0] - here[0], pole[1] - here[1]) < radius
            cv2.circle(panel, centre, max(1, int(round(radius * scale))), DANGER if inside else POLE,
                       2 if inside else 1, cv2.LINE_AA)

    drone = px(*here)
    if cbf:
        _arrow(panel, drone, request, MAP_ARROW_PX, REQUEST, 1)
    _arrow(panel, drone, sent, MAP_ARROW_PX, SENT, 2)
    cv2.circle(panel, drone, 5, TEXT, -1, cv2.LINE_AA)
    _text(panel, "forward up, left left", (MAP_W - 168, CAM_H - 6), 0.4, MUTED)


def _status(canvas, record, cbf, config, request, sent, latency_s):
    y0 = CAM_H
    navigating = record.get("phase") == "navigating"
    badge, colour = ("NAVIGATING", SENT) if navigating else ("GROUND / HOVER", MUTED)
    cv2.rectangle(canvas, (12, y0 + 14), (12 + 12 * len(badge) + 16, y0 + 42), colour, -1)
    _text(canvas, badge, (20, y0 + 35), 0.55, BG, 2)
    _text(canvas, config.get("title", ""), (220, y0 + 35), 0.55, TEXT)
    if latency_s is not None:
        _text(canvas, f"camera -> command {1000 * latency_s:.0f} ms", (W - 250, y0 + 35), 0.5, MUTED)

    mode = record.get("mode")
    side = {1: "left", -1: "right"}.get(record.get("side"), "none")
    rule = f"Rule: {MODES.get(mode, mode)}   side {side}" if mode else f"Side: {side}"
    _text(canvas, rule, (20, y0 + 72))
    pos = record.get("pos")
    if navigating and pos is not None:
        land = float(config.get("land_after_m") or 3.05)
        _text(canvas, f"forward {pos[0]:+.2f} / {land:g} m    left {pos[1]:+.2f} m", (W - 330, y0 + 72), 0.55)

    if cbf:
        _text(canvas, f"request  vx {request[0]:+.2f}  vy {request[1]:+.2f}", (20, y0 + 106), 0.55, REQUEST)
        _text(canvas, "->", (318, y0 + 106), 0.55, MUTED)
    _text(canvas, f"sent  vx {sent[0]:+.2f}  vy {sent[1]:+.2f}", (354 if cbf else 20, y0 + 106), 0.55, SENT)

    h_min = cbf.get("h_min")
    h = f"   h_min {h_min:+.3f}" if isinstance(h_min, (int, float)) else ""
    if not cbf:
        line, colour = ("CBF off" if config.get("keep_out_m") is None else "CBF: waiting for the first step"), MUTED
    elif cbf.get("active") and cbf.get("feasible") is False:
        line, colour = f"CBF: NO SAFE COMMAND - inside a keep-out circle, backing out{h}", DANGER
    elif cbf.get("active"):
        line, colour = f"CBF changed the command{h}", WARN
    else:
        line, colour = f"CBF: request is safe, sent as is{h}", SENT
    _text(canvas, line, (20, y0 + 140), 0.55, colour)
    _text(canvas, "Q closes this window; the flight carries on", (W - 352, y0 + 140), 0.45, MUTED)


# ---------------------------------------------------------------------------------------------------------
# Viewer process
# ---------------------------------------------------------------------------------------------------------

def serve(stream):
    config = read_message(stream)
    latest, fresh, ended = [None], Event(), Event()

    def receive():
        try:
            while (message := read_message(stream)) is not None:
                latest[0] = message
                fresh.set()
        except (EOFError, OSError, pickle.UnpicklingError):
            pass
        ended.set()
        fresh.set()

    Thread(target=receive, name="live-view-reader", daemon=True).start()
    window = f"Live decisions - {config.get('title', '')}"
    state, warned = {}, False
    canvas = draw({}, config, state)
    cv2.imshow(window, canvas)
    while True:
        if fresh.is_set():
            fresh.clear()
            if latest[0] is not None:
                try:
                    canvas = draw(latest[0], config, state)
                except Exception:
                    if not warned:
                        print("live view: could not draw a frame (the flight is unaffected):", file=sys.stderr)
                        traceback.print_exc()
                        warned = True
            if ended.is_set():
                cv2.rectangle(canvas, (0, 0), (CAM_W, 34), BG, -1)
                _text(canvas, "Flight over - press Q or close this window", (12, 24), 0.6, WARN)
            cv2.imshow(window, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        try:
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    serve(sys.stdin.buffer)
