"""Numpy closed forms for the built-in gate-shape SDFs (independent of the kernels)."""
import numpy as np


def _box2(y, z, hy, hz):
    qy, qz = np.abs(y) - hy, np.abs(z) - hz
    return np.hypot(np.maximum(qy, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qy, qz), 0)


def _extrude(d2, x, h):
    wx, wy = d2, np.abs(x) - h
    return np.hypot(np.maximum(wx, 0), np.maximum(wy, 0)) + np.minimum(np.maximum(wx, wy), 0)


def square_frame_sdf(p, hs, border, depth):
    p = np.asarray(p, np.float64)
    d2 = np.maximum(_box2(p[:, 1], p[:, 2], hs + border, hs + border),
                    -_box2(p[:, 1], p[:, 2], hs, hs))
    return _extrude(d2, p[:, 0], depth / 2)


def round_frame_sdf(p, hs, border, depth):
    p = np.asarray(p, np.float64)
    d2 = np.abs(np.hypot(p[:, 1], p[:, 2]) - (hs + border / 2)) - border / 2
    return _extrude(d2, p[:, 0], depth / 2)
