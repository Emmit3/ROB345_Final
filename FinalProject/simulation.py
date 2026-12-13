"""Closed-loop camera and velocity-control test for the indoor pole course."""

import json
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

import cv2
import numpy as np
import torch

from landing import ForwardDistance


# Positions in meters from the start, positive x forward and positive y left.
LAYOUTS = {
    "open": (),
    "center": ((1.15, 0.0),),
    "slalom": ((0.85, .10), (1.55, -.12), (2.15, .10)),
    "mirrored": ((0.85, -.10), (1.55, .12), (2.15, -.10)),
}
APPEARANCES = ("nominal", "pink-poles", "dim-room")
REALISM = ("nominal", "calibrated")
from pole_features import DEMO_RATE_HZ

CONTROL_PERIOD = 1 / DEMO_RATE_HZ   # one policy step per demo frame; the fitted delays are in demo frames too
GOAL_HALF_WIDTH = .25
DRONE_MASS = .04


def apply_calibration(xml, cal, appearance, camera_fovy, render_size):
    """Real colours, turf strip, end wall distance and a wide straight camera for the fisheye remap."""
    from sim_calibration import bgr_to_rgba_string

    # Geom colours that render as the measured camera colours (see correct_render_colors).
    colors = cal.get("render_colors") or {k: v["bgr_median"] for k, v in cal["colors"].items()}
    cam = cal["camera"]
    world = xml.find("worldbody")
    visual = xml.find("visual")
    visual.find("global").set("offwidth", str(render_size[0]))
    visual.find("global").set("offheight", str(render_size[1]))
    # Mostly ambient light so rendered colours stay close to the measured camera colours. The
    # headlight follows each cube-map face, so only its ambient term is used to avoid seams.
    visual.find("headlight").set("ambient", ".78 .78 .78")
    visual.find("headlight").set("diffuse", "0 0 0")
    world.find("light").set("diffuse", ".25 .25 .25")
    turf = [c for c in colors["turf"]]
    texture = xml.find("asset/texture[@name='grass']")
    texture.set("rgb1", bgr_to_rgba_string(turf)[:-2])
    texture.set("markrgb", bgr_to_rgba_string([c * 1.25 for c in turf])[:-2])
    texture.set("random", ".35")
    # Room fitted to the real frames: turf strip, side walls at its edges, a white end wall at
    # the fitted distance with the lime panel on it, and a white ceiling. The real room is wider
    # than the 2.1 m default.
    white = bgr_to_rgba_string(colors["white"])
    end_x, center_y, half_w = cam["end_wall_x"], cam["turf_center_y"], cam["turf_half_width"]
    x_mid, x_half = (end_x - 1.4) / 2, (end_x + 1.4) / 2
    floor = world.find("geom[@name='floor']")
    floor.set("material", "")
    floor.set("rgba", white)
    ElementTree.SubElement(world, "geom", name="turf", type="box", contype="0", conaffinity="0",
                           pos=f"{x_mid:.3f} {center_y:.3f} .0005", size=f"{x_half:.3f} {half_w:.3f} .0005",
                           material="turf")
    for name, side in (("left_wall", 1), ("right_wall", -1)):
        wall = world.find(f"geom[@name='{name}']")
        wall.set("pos", f"{x_mid:.3f} {center_y + side * (half_w + .03):.3f} 1.25")
        wall.set("size", f"{x_half:.3f} .025 1.25")
        wall.set("rgba", white)
    end = world.find("geom[@name='end_wall']")
    end.set("pos", f"{end_x:.3f} {center_y:.3f} 1.25")
    end.set("size", f".025 {half_w + .1:.3f} 1.25")
    end.set("rgba", white)
    ElementTree.SubElement(world, "geom", name="end_panel", type="box", contype="0", conaffinity="0",
                           pos=f"{end_x - .03:.3f} 0 1.25", size=f".005 {cam['end_panel_half_width']:.3f} 1.25",
                           rgba=bgr_to_rgba_string(colors["end_wall"]))
    ElementTree.SubElement(world, "geom", name="ceiling", type="box", contype="0", conaffinity="0",
                           pos=f"{x_mid:.3f} {center_y:.3f} 2.5", size=f"{x_half:.3f} {half_w + .1:.3f} .02",
                           rgba=white)
    for marker in world.findall("geom"):
        if marker.get("name") is None and marker.get("contype") == "0":   # old turf edge lines
            world.remove(marker)
    dyn = cal["dynamics"]
    actuators = xml.find("actuator").findall("velocity")
    for actuator, axis in zip(actuators, ("forward", "lateral")):
        actuator.set("kv", f"{DRONE_MASS / dyn[axis]['tau_s']:.4f}")     # first-order lag tau = m / kv
    from sim_calibration import CUBE_FACES
    drone = world.find("body[@name='drone']")
    camera = drone.find("camera[@name='fpv']")
    for name, _, right, up in CUBE_FACES:     # 90-degree cube-map faces for the fisheye remap
        face = camera if name == "fpv" else ElementTree.SubElement(drone, "camera", name=name, pos=camera.get("pos"))
        face.set("xyaxes", " ".join(str(c) for c in (*right, *up)))
        face.set("fovy", f"{camera_fovy:.3f}")
    return None if appearance == "pink-poles" else bgr_to_rgba_string(colors["pole"])


def make_course(mujoco, layout, target, appearance="nominal", realism="nominal", calibration=None,
                camera_fovy=None, render_size=(960, 720)):
    xml = ElementTree.parse(Path(__file__).with_name("simulation_room.xml"))
    world = xml.find("worldbody")
    world.find("body[@name='goal']").set("pos", f"{target} 0 0")
    pole_color = ".92 .34 .51 1" if appearance == "pink-poles" else ".08 .20 .82 1"
    if realism == "calibrated":
        fitted_pole = apply_calibration(xml, calibration, appearance, camera_fovy or 90, render_size)
        pole_color = fitted_pole or pole_color
        if fitted_pole is None:   # pink: keep the hue, match the measured brightness of the real poles
            pole_color = ".85 .30 .47 1"
    if appearance == "dim-room":
        headlight = xml.find("visual/headlight")
        headlight.set("ambient", ".26 .26 .26")
        headlight.set("diffuse", ".3 .3 .3")
        light = world.find("light")
        light.set("ambient", ".05 .05 .05")
        light.set("diffuse", ".32 .32 .32")
        light.set("specular", "0 0 0")
    for i, (x, y) in enumerate(LAYOUTS[layout], start=1):
        ElementTree.SubElement(world, "geom", name=f"pole_{i}", type="cylinder",
                               pos=f"{x} {y} .75", size=".06 .75", rgba=pole_color)
    return mujoco.MjModel.from_xml_string(ElementTree.tostring(xml.getroot(), encoding="unicode"))


def drone_contact(model, data, airframe):
    ground = False
    for contact in data.contact[:data.ncon]:
        if airframe not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == airframe else contact.geom1
        name = model.geom(other).name
        if name != "floor":
            return name
        ground = True
    return "floor" if ground else None


def camera_frame(renderer, data):
    renderer.update_scene(data, camera="fpv")
    return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)


def write_frame(writer, image, layout, phase, data):
    frame = cv2.copyMakeBorder(image, 0, 48, 0, 0, cv2.BORDER_CONSTANT)
    x, y, z = data.qpos
    cv2.putText(frame, f"{layout}   {phase}   {data.time:.2f} s", (12, 499),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"forward {x:.2f} m    left {y:.2f} m    height {z:.2f} m", (12, 520),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (220, 220, 220), 1, cv2.LINE_AA)
    writer.write(frame)


@contextmanager
def record_video(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}-{uuid4().hex}.mp4")
    try:
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"),
                                 round(1 / CONTROL_PERIOD), (640, 528))
        try:
            if not writer.isOpened():
                raise OSError(f"Could not write {path}")
            yield writer
        finally:
            writer.release()
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class RealFlight:
    """Fitted command delay, speed gain, velocity noise, camera latency and attitude for one episode."""

    def __init__(self, cal, camera, seed):
        self.dyn = cal["dynamics"]
        self.camera = camera
        self.rng = np.random.default_rng(seed)
        camera.rng = self.rng
        camera.new_episode()
        delay = max(self.dyn["forward"]["delay_steps"], self.dyn["lateral"]["delay_steps"])
        self.commands = deque([(0., 0.)] * delay)
        self.frames = deque(maxlen=cal["latency"]["image_lag_steps"] + 1)
        self.disturbance = np.zeros(2)
        self.previous_velocity = np.zeros(2)

    def observe(self, renderer, data):
        velocity = np.array(data.qvel[:2])
        acceleration = (velocity - self.previous_velocity) / CONTROL_PERIOD
        self.previous_velocity = velocity
        self.frames.append(self.camera.frame(renderer, data, acceleration))
        return self.frames[0]          # the receiver's image lags the drone by the fitted frames

    def actuate(self, command):
        self.commands.append((float(command[0]), float(command[1])))
        vx, vy = self.commands.popleft()
        # Slowly varying velocity error with the residual spread of the real logs.
        std = np.array([self.dyn["forward"]["residual_std_mps"], self.dyn["lateral"]["residual_std_mps"]])
        self.disturbance = .8 * self.disturbance + np.sqrt(1 - .8 ** 2) * self.rng.normal(0, std)
        return (self.dyn["forward"]["gain"] * vx + self.disturbance[0],
                self.dyn["lateral"]["gain"] * vy + self.disturbance[1])


def episode(mujoco, model, renderer, policy, layout, seed, target, seconds, writer=None, flight=None):
    data = mujoco.MjData(model)
    data.qpos[2] = .5  # The policy takes over after takeoff and stabilized hover.
    if hasattr(policy, "reset"):
        policy.reset(seed)
    if hasattr(policy, "set_clock"):
        policy.set_clock(lambda: float(data.time))   # plans are timed in simulated seconds
    mujoco.mj_forward(model, data)
    generator = torch.Generator().manual_seed(seed)
    goal = ForwardDistance(target, start_x=float(data.qpos[0]))
    airframe = model.geom("airframe").id
    substeps = max(1, round(CONTROL_PERIOD / model.opt.timestep))
    model.opt.timestep = CONTROL_PERIOD / substeps   # so control steps land exactly on the demo rate
    descent_at = None
    descent_forward_m = None
    reason = None
    hit = None
    outcome = None
    while outcome is None:
        if descent_at is None:
            if goal.observe(float(data.qpos[0])) is not None:
                reason = "distance"
            elif data.time >= seconds:
                reason = "timeout"
            if reason:
                descent_at = float(data.time)
                descent_forward_m = round(float(data.qpos[0]) - goal.start_x, 4)

        if descent_at is None or writer is not None:
            frame = camera_frame(renderer, data) if flight is None else flight.observe(renderer, data)
        if descent_at is None:
            if hasattr(policy, "observe_state"):   # rule policies also use the (flow-deck) position
                policy.observe_state(float(data.qpos[0]), float(data.qpos[1]))
            command = policy.plan_frame(frame, generator=generator)[0]
            if flight is not None:
                command = flight.actuate(command)
            data.ctrl[:] = (command[0], command[1], 0)
        else:
            data.ctrl[:] = (0, 0, -.2)
        if writer is not None:
            write_frame(writer, frame, layout, "steering" if descent_at is None else "landing", data)

        for _ in range(substeps):
            mujoco.mj_step(model, data)
            contact = drone_contact(model, data, airframe)
            if contact == "floor" and descent_at is not None:
                inside = abs(data.qpos[0] - target) <= GOAL_HALF_WIDTH and abs(data.qpos[1]) <= GOAL_HALF_WIDTH
                outcome = "timeout" if reason == "timeout" else ("in_goal" if inside else "outside_goal")
            elif contact is not None:
                hit, outcome = contact, "collision"
            elif descent_at is not None and data.time - descent_at > 5:
                outcome = "landing_timeout"
            if outcome:
                break

    if writer is not None:
        final = camera_frame(renderer, data) if flight is None else flight.observe(renderer, data)
        write_frame(writer, final, layout, f"{outcome} {hit or ''}".strip(), data)
    return dict(layout=layout, seed=seed, outcome=outcome, contact=hit,
                elapsed_s=round(float(data.time), 3), end_xyz_m=data.qpos.round(3).tolist(),
                descent_at_s=None if descent_at is None else round(descent_at, 3),
                descent_forward_m=descent_forward_m, descent_reason=reason)


def run_simulation(args, policy):
    try:
        import mujoco
    except ImportError as exc:
        raise SystemExit("Install the simulation dependency with: python -m pip install mujoco") from exc

    realism = getattr(args, "realism", "nominal")
    cal = camera = None
    width, height = 640, 480
    if realism == "calibrated":
        from sim_calibration import CalibratedCamera, load_calibration
        cal = load_calibration(args.calibration)
        camera = CalibratedCamera(cal, np.random.default_rng(args.seed))
        width, height = camera.render_w, camera.render_h

    rows = []
    for layout in args.layout:
        model = make_course(mujoco, layout, args.land_after_m, args.appearance, realism, cal,
                            camera.render_fovy if camera else None, (width, height))
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for i in range(args.episodes):
                seed = args.seed + i
                recording = nullcontext()
                if args.video and i == 0:
                    folder = args.video_dir or Path(__file__).resolve().parent / "labeled_videos" / "simulation"
                    run = args.checkpoint.resolve().parent.name
                    appearance = "" if args.appearance == "nominal" else f"-{args.appearance}"
                    tag = "-calibrated" if realism == "calibrated" else ""
                    if getattr(args, "noise", "fresh") == "fixed" or getattr(args, "smoothing", 0):
                        tag += f"-{getattr(args, 'noise', 'fresh')}noise-smooth{getattr(args, 'smoothing', 0):g}"
                    path = folder / f"{run}-{args.checkpoint.stem}-{layout}{appearance}{tag}-seed{seed}-{args.land_after_m:g}m.mp4"
                    recording = record_video(path)
                flight = RealFlight(cal, camera, seed) if camera else None
                with recording as writer:
                    row = episode(mujoco, model, renderer, policy, layout, seed,
                                  args.land_after_m, args.seconds, writer, flight)
                rows.append(row)
                print(f"{layout} seed {seed}: {row['outcome']} at {row['elapsed_s']} s", flush=True)
    report = dict(checkpoint=str(args.checkpoint), appearance=args.appearance, realism=realism,
                  noise=getattr(args, "noise", "fresh"), smoothing=getattr(args, "smoothing", 0.0),
                  target_m=args.land_after_m, timeout_s=args.seconds,
                  counts=dict(Counter(row["outcome"] for row in rows)), episodes=rows)
    if args.results is not None:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"]))
    return report
