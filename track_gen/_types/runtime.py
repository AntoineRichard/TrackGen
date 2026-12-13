"""Shared Warp runtime helpers (Layer 0).

Zero imports from any other ``track_gen`` subpackage.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import warp as wp

__all__ = [
    "_BIG",
    "_init",
    "_is_attr_key",
    "_is_capturing",
    "_max_valid_perimeter",
    "_outside_track_gen_stacklevel",
    "_sync",
]

_BIG = 1.0e30
_INITED = False

# Matches "<package>.<name>" (at least two dotted Python identifiers), matching the
# suffix of track_gen.plugin.channels.PLUGIN_CHANNEL without importing plugin/.
_ATTR_KEY_RE = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)+$")


def _is_attr_key(key: str) -> bool:
    """True when ``key`` is a valid plugin attribute key ``'<package>.<name>'``."""
    return isinstance(key, str) and bool(_ATTR_KEY_RE.match(key))


def _outside_track_gen_stacklevel() -> int:
    """Attribute a warning from the caller of this helper to the user's frame."""
    frame, level = sys._getframe(1), 1
    while frame is not None:
        name = frame.f_globals.get("__name__", "")
        if name != "track_gen" and not name.startswith("track_gen."):
            break
        frame, level = frame.f_back, level + 1
    return level


def _init() -> None:
    """Initialize Warp once (idempotent). Must run before any wp.launch."""
    global _INITED
    if not _INITED:
        wp.init()
        _INITED = True


def _is_capturing(device, stream: "wp.Stream | None" = None) -> bool:
    """True when ``stream`` (default: ``device``'s current stream) is capturing."""
    dev = wp.get_device(device)
    if not dev.is_cuda:
        return False
    s = stream if stream is not None else dev.stream
    return bool(s.is_capturing or dev.is_capturing)


def _sync(device, stream: "wp.Stream | None" = None) -> None:
    """Debug-only host sync; a no-op unless ``TRACKGEN_DEBUG_SYNC=1``."""
    if os.environ.get("TRACKGEN_DEBUG_SYNC") != "1":
        return
    dev = wp.get_device(device)
    if dev.is_cuda and not _is_capturing(dev, stream):
        wp.synchronize_stream(stream if stream is not None else dev.stream)


def _max_valid_perimeter(
    points_wp: wp.array,
    count_wp: wp.array,
    valid_wp: wp.array,
    E: int,
    n_max: int,
) -> float:
    """Return the maximum closed-loop 3D polyline perimeter across valid envs.

    Host-side readback used at construction time by ``CheckpointSampler`` and
    ``PropSampler`` when deriving buffer capacities from the current batch.
    Returns ``0.0`` when no env is valid with at least 3 points.
    """
    pts = points_wp.numpy().reshape(E, n_max, 3)
    counts = count_wp.numpy()
    valid = valid_wp.numpy()
    best = 0.0
    for e in range(E):
        m = int(min(counts[e], n_max))
        if valid[e] == 0 or m < 3:
            continue
        poly = pts[e, :m]
        seg = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)
        best = max(best, float(seg.sum()))
    return best

