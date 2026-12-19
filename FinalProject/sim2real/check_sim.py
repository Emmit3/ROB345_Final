"""Plumbing checks for sim.py. Run: python sim2real/check_sim.py [--device cuda]

1. Matches MuJoCo: the same command sequence through simulation_room.xml's drone and
   through PoleCourse (default Dynamics) gives the same trajectory.
2. Delay works: with a delay of d seconds, the velocity starts moving d later.
3. Raycast agrees with geometry on hand-built cases.
4. Speed: random-command steps per second at 4096 worlds.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim as S  # noqa: E402


def check_mujoco(device):
    import mujoco
    xml = (Path(__file__).resolve().parents[1] / "simulation_room.xml").read_text()
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[2] = .5
    mujoco.mj_forward(model, data)
    substeps = round(S.CONTROL_PERIOD / model.opt.timestep)

    cfg = S.SimConfig(num_worlds=1, device=device)
    cfg.dynamics.substeps = substeps
    course = S.PoleCourse(cfg)
    course.reset(layout="open")

    g = torch.Generator().manual_seed(0)
    cmds = (torch.rand(80, 2, generator=g) - .5) * .6
    worst = 0.0
    for cmd in cmds:
        data.ctrl[:] = (cmd[0].item(), cmd[1].item(), 0)
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        course.step(cmd[None].to(device))
        err = (torch.tensor(data.qpos[:2], dtype=torch.float32) - course.pos[0].cpu()).abs().max().item()
        worst = max(worst, err)
    print(f"[mujoco] {len(cmds)} ticks, timestep {model.opt.timestep}s x {substeps}: "
          f"max position gap {worst * 1000:.2f} mm")
    return worst


def check_delay(device):
    cfg = S.SimConfig(num_worlds=3, device=device)
    cfg.dynamics.delay_s = (0.0, 0.12)   # sizes the command history
    course = S.PoleCourse(cfg)
    course.reset(layout="open")
    course.delay[:] = torch.tensor([0.0, 0.05, 0.12], device=device)
    first_move = [None] * 3
    for tick in range(10):
        course.step(torch.tensor([[.3, 0.]] * 3, device=device))
        for i in range(3):
            if first_move[i] is None and course.vel[i, 0] > 1e-4:
                first_move[i] = tick
    # Expect tick 0, 1 and 2 (0.12 s delay acts 0.02 s into tick 2).
    print(f"[delay] first tick with motion for delays 0, 0.05, 0.12 s: {first_move}")
    return first_move == [0, 1, 2]


def check_raycast(device):
    cfg = S.SimConfig(num_worlds=1, device=device)
    course = S.PoleCourse(cfg)
    course.reset(layout="center")                     # one pole at (1.15, 0)
    d = course.raycast(torch.tensor([0.0, math.pi / 2]), max_range=10)[0]
    want_pole = 1.15 - S.POLE_RADIUS - S.CAMERA_OFFSET_X
    want_wall = S.WALL_Y
    ok = abs(d[0] - want_pole) < 1e-4 and abs(d[1] - want_wall) < 1e-4
    print(f"[raycast] ahead {d[0]:.4f} (want {want_pole:.4f}), left {d[1]:.4f} (want {want_wall:.4f})")
    return ok


def check_speed(device, worlds=4096, ticks=500):
    cfg = S.SimConfig(num_worlds=worlds, device=device)
    course = S.PoleCourse(cfg)
    course.reset()
    bearings = torch.linspace(-S.CAMERA_HFOV / 2, S.CAMERA_HFOV / 2, 32)
    for _ in range(5):
        course.step(torch.rand(worlds, 2, device=device) * .4 - .2)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    crashes = 0
    for _ in range(ticks):
        cmd = torch.rand(worlds, 2, device=device) * .4 - .1
        ev = course.step(cmd)
        course.raycast(bearings)
        done = ev["hit_pole"] | ev["hit_wall"]
        crashes += int(done.sum())
        course.reset(done.nonzero().flatten())
    if device == "cuda":
        torch.cuda.synchronize()
    sec = time.perf_counter() - start
    print(f"[speed] {worlds} worlds x {ticks} ticks in {sec:.2f}s = {worlds * ticks / sec:,.0f} world-steps/s "
          f"({crashes} random-command crashes reset)")
    print(f"[layouts] pole counts in a fresh draw: {torch.bincount(course.pole_mask.sum(-1)).tolist()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    gap = check_mujoco(args.device)
    ok = [gap < 1e-3, check_delay(args.device), check_raycast(args.device)]
    check_speed(args.device)
    print("ALL CHECKS PASS" if all(ok) else f"FAILED: {ok}")
