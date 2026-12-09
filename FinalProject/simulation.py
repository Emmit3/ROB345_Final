"""Closed-loop camera and velocity-control test for the indoor pole course."""

import json
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

import cv2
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
CONTROL_PERIOD = .05
GOAL_HALF_WIDTH = .25


def make_course(mujoco, layout, target, appearance="nominal"):
    xml = ElementTree.parse(Path(__file__).with_name("simulation_room.xml"))
    world = xml.find("worldbody")
    world.find("body[@name='goal']").set("pos", f"{target} 0 0")
    pole_color = ".92 .34 .51 1" if appearance == "pink-poles" else ".08 .20 .82 1"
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


def episode(mujoco, model, renderer, policy, layout, seed, target, seconds, writer=None):
    data = mujoco.MjData(model)
    data.qpos[2] = .5  # The policy takes over after takeoff and stabilized hover.
    mujoco.mj_forward(model, data)
    generator = torch.Generator().manual_seed(seed)
    goal = ForwardDistance(target, start_x=float(data.qpos[0]))
    airframe = model.geom("airframe").id
    substeps = round(CONTROL_PERIOD / model.opt.timestep)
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
            frame = camera_frame(renderer, data)
        if descent_at is None:
            command = policy.plan_frame(frame, generator=generator)[0]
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
        write_frame(writer, camera_frame(renderer, data), layout, f"{outcome} {hit or ''}".strip(), data)
    return dict(layout=layout, seed=seed, outcome=outcome, contact=hit,
                elapsed_s=round(float(data.time), 3), end_xyz_m=data.qpos.round(3).tolist(),
                descent_at_s=None if descent_at is None else round(descent_at, 3),
                descent_forward_m=descent_forward_m, descent_reason=reason)


def run_simulation(args, policy):
    try:
        import mujoco
    except ImportError as exc:
        raise SystemExit("Install the simulation dependency with: python -m pip install mujoco") from exc

    rows = []
    for layout in args.layout:
        model = make_course(mujoco, layout, args.land_after_m, args.appearance)
        with mujoco.Renderer(model, height=480, width=640) as renderer:
            for i in range(args.episodes):
                seed = args.seed + i
                recording = nullcontext()
                if args.video and i == 0:
                    folder = args.video_dir or Path(__file__).resolve().parent / "labeled_videos" / "simulation"
                    run = args.checkpoint.resolve().parent.name
                    appearance = "" if args.appearance == "nominal" else f"-{args.appearance}"
                    path = folder / f"{run}-{args.checkpoint.stem}-{layout}{appearance}-seed{seed}-{args.land_after_m:g}m.mp4"
                    recording = record_video(path)
                with recording as writer:
                    row = episode(mujoco, model, renderer, policy, layout, seed,
                                  args.land_after_m, args.seconds, writer)
                rows.append(row)
                print(f"{layout} seed {seed}: {row['outcome']} at {row['elapsed_s']} s", flush=True)
    report = dict(checkpoint=str(args.checkpoint), appearance=args.appearance,
                  target_m=args.land_after_m, timeout_s=args.seconds,
                  counts=dict(Counter(row["outcome"] for row in rows)), episodes=rows)
    if args.results is not None:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"]))
    return report
