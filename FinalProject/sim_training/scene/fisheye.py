"""Camera geometry copied verbatim from sim_calibration.py (which imports torch via dataloader), so sim
workers stay light (~60 MB instead of ~520 MB each)."""
import numpy as np

FRAME_W, FRAME_H = 640, 480


def rot_y(a):   # positive a: nose (+x) down
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(b):   # positive b: left (+y) side up
    c, s = np.cos(b), np.sin(b)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(y):
    c, s = np.cos(y), np.sin(y)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fisheye_theta(r, f, k1):
    """Angle from the optical axis for image radius r under r = f (theta + k1 theta^3)."""
    th = r / f
    for _ in range(10):
        th = th - (th + k1 * th ** 3 - r / f) / (1 + 3 * k1 * th ** 2)
    return th


def camera_rays(u, v, f, k1, cy, cx=FRAME_W / 2):
    """Unit rays in the camera body frame (x forward, y left, z up) for pixel coordinates."""
    du, dv = u - cx, v - cy
    r = np.hypot(du, dv) + 1e-9
    th = np.clip(fisheye_theta(r, f, k1), 0, np.radians(89))
    return np.stack([np.cos(th), -np.sin(th) * du / r, -np.sin(th) * dv / r], -1)
