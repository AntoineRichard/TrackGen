"""Layer 0 core layout and runtime primitives.

Zero imports from any other ``track_gen`` subpackage.
"""
from __future__ import annotations

from .layout import Layout, _canonical_device, _dtype_name, _fmt_layout, _layout_key
from .runtime import (
    _BIG,
    _init,
    _is_attr_key,
    _is_capturing,
    _outside_track_gen_stacklevel,
    _sync,
)

__all__ = [
    "Layout",
]
