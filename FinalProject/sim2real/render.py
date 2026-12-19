"""Render the drone's camera for many worlds with MuJoCo, with visual domain randomization.

The batched torch sim owns the dynamics; MuJoCo only draws the scene for given drone
positions, pole layouts and per-episode looks. Worlds are split over a pool of processes,
each with its own EGL context.

Image: 96x128 render of the 480x640 camera (1/5 scale), top 22 rows dropped to match the
110-row crop of the real data -> 74x128 RGB uint8.

Added vs simulation_room.xml: low side rails like the real course (geometry eyeballed from
real frames: about 0.3-0.45 m high at |y| = 0.9 m; NOT measured).
"""

import os
import xml.etree.ElementTree as ET
from multiprocessing import get_context
from pathlib import Path

import numpy as np

H_RENDER, W_RENDER, CROP = 96, 128, 22
IMG_H, IMG_W = H_RENDER - CROP, W_RENDER
MAX_POLES = 4
XML = Path(__file__).resolve().parents[1] / "simulation_room.xml"


def build_xml():
    root = ET.parse(XML).getroot()
    world = root.find("worldbody")
    for i in range(MAX_POLES):
        ET.SubElement(world, "geom", name=f"pole_{i}", type="cylinder", pos="-50 0 .75", size=".06 .75",
                      rgba=".08 .20 .82 1", contype="0", conaffinity="0")
    for side in (1, -1):
        ET.SubElement(world, "geom", name=f"rail_{'l' if side > 0 else 'r'}", type="box",
                      pos=f"1.4 {0.9 * side} .38", size="2.8 .015 .015", rgba=".5 .5 .5 1", contype="0", conaffinity="0")
    root.find("visual").find("global").set("offwidth", str(W_RENDER))
    root.find("visual").find("global").set("offheight", str(H_RENDER))
    return ET.tostring(root, encoding="unicode")


def sample_looks(n, rng):
    """Per-episode visual randomization (numpy dict of arrays)."""
    import colorsys
    def hsv(h, s, v):
        return np.array([colorsys.hsv_to_rgb(*x) for x in zip(h, s, v)])
    return dict(
        pole=hsv(rng.uniform(0, 1, n), rng.uniform(0.3, 1, n), rng.uniform(0.3, 1, n)),
        wall=hsv(rng.uniform(0, 1, n), rng.uniform(0, 0.4, n), rng.uniform(0.5, 1, n)),
        floor=hsv(rng.uniform(0.15, 0.45, n), rng.uniform(0.1, 0.8, n), rng.uniform(0.15, 0.7, n)),
        rail=rng.uniform(0.2, 0.8, (n, 1)) * np.ones((1, 3)),
        rail_on=rng.uniform(size=n) < 0.8,
        light=rng.uniform(0.15, 1.0, n),
        ambient=rng.uniform(0.05, 0.6, n),
    )


_W = {}


def _init(device_id):
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(device_id)
    import mujoco
    m = mujoco.MjModel.from_xml_string(build_xml())
    d = mujoco.MjData(m)
    _W.update(mujoco=mujoco, m=m, d=d, r=mujoco.Renderer(m, H_RENDER, W_RENDER),
              poles=[m.geom(f"pole_{i}").id for i in range(MAX_POLES)],
              rails=[m.geom("rail_l").id, m.geom("rail_r").id],
              walls=[m.geom(n).id for n in ("left_wall", "right_wall", "end_wall")],
              turf=m.material("turf").id, cam=m.camera("fpv").id, cam_quat=m.cam_quat[m.camera("fpv").id].copy())


def _render(job):
    mj, m, d, r = _W["mujoco"], _W["m"], _W["d"], _W["r"]
    pos, poles, pole_r, mask, yaw, looks = job
    out = np.empty((len(pos), IMG_H, IMG_W, 3), np.uint8)
    q = np.empty(4)
    for i in range(len(pos)):
        for k, g in enumerate(_W["poles"]):
            if mask[i, k]:
                m.geom_pos[g] = (poles[i, k, 0], poles[i, k, 1], 0.75)
                m.geom_size[g, 0] = pole_r[i, k]
            else:
                m.geom_pos[g] = (-50, 0, 0.75)
            m.geom_rgba[g, :3] = looks["pole"][i]
        for g in _W["rails"]:
            m.geom_rgba[g, 3] = 1.0 if looks["rail_on"][i] else 0.0
            m.geom_rgba[g, :3] = looks["rail"][i]
        for g in _W["walls"]:
            m.geom_rgba[g, :3] = looks["wall"][i]
        m.mat_rgba[_W["turf"], :3] = looks["floor"][i] / 0.25        # material tints the green texture
        m.light_diffuse[0] = looks["light"][i]
        m.vis.headlight.diffuse[:] = looks["light"][i] * 0.6
        m.vis.headlight.ambient[:] = looks["ambient"][i]
        mj.mju_mulQuat(q, np.array([np.cos(yaw[i] / 2), 0, 0, np.sin(yaw[i] / 2)]), _W["cam_quat"])
        m.cam_quat[_W["cam"]] = q
        d.qpos[:3] = (pos[i, 0], pos[i, 1], 0.5)
        mj.mj_kinematics(m, d)
        mj.mj_camlight(m, d)
        r.update_scene(d, camera="fpv")
        out[i] = r.render()[CROP:]
    return out


class Renderer:
    def __init__(self, processes=16, device_id=1):
        self.pool = get_context("spawn").Pool(processes, initializer=_init, initargs=(device_id,))
        self.n = processes

    def __call__(self, pos, poles, pole_r, mask, yaw, looks):
        """All numpy; returns (B, IMG_H, IMG_W, 3) uint8."""
        chunks = np.array_split(np.arange(len(pos)), self.n)
        jobs = [(pos[c], poles[c], pole_r[c], mask[c], yaw[c], {k: v[c] for k, v in looks.items()}) for c in chunks if len(c)]
        return np.concatenate(self.pool.map(_render, jobs), 0)

    def close(self):
        self.pool.close()
        self.pool.join()


if __name__ == "__main__":
    import cv2
    rng = np.random.default_rng(0)
    n = 16
    pos = np.stack([rng.uniform(0, 1.5, n), rng.uniform(-0.3, 0.3, n)], 1)
    poles = np.stack([rng.uniform(0.6, 2.3, (n, 4)), rng.uniform(-0.6, 0.6, (n, 4))], -1)
    R = Renderer(4)
    imgs = R(pos, poles, np.full((n, 4), 0.06), rng.uniform(size=(n, 4)) < 0.7, rng.uniform(-0.05, 0.05, n), sample_looks(n, rng))
    R.close()
    grid = np.concatenate([np.concatenate(list(imgs[r * 4:(r + 1) * 4]), 1) for r in range(4)], 0)
    out = Path(__file__).resolve().parent / "render_samples.png"
    cv2.imwrite(str(out), cv2.resize(grid[..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    print("wrote", out, imgs.shape)
