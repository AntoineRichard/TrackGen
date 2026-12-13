"""Device-side dynamic-parameter and persistent-input latch kernels (Layer 0).

Copies per-env ``live[e]`` arrays into snapshot ``work[e]`` arrays at the start of each
generation (either unconditionally or under a per-env ``mask``).
"""
from __future__ import annotations

import warp as wp

__all__ = ["_LATCH_ALL", "_LATCH_MASKED"]


@wp.kernel
def _latch_all_f32_k(live: wp.array(dtype=wp.float32), work: wp.array(dtype=wp.float32)):
    e = wp.tid()
    work[e] = live[e]


@wp.kernel
def _latch_all_i32_k(live: wp.array(dtype=wp.int32), work: wp.array(dtype=wp.int32)):
    e = wp.tid()
    work[e] = live[e]


@wp.kernel
def _latch_masked_f32_k(live: wp.array(dtype=wp.float32), mask: wp.array(dtype=wp.int32),
                        work: wp.array(dtype=wp.float32)):
    e = wp.tid()
    if mask[e] != 0:
        work[e] = live[e]


@wp.kernel
def _latch_masked_i32_k(live: wp.array(dtype=wp.int32), mask: wp.array(dtype=wp.int32),
                        work: wp.array(dtype=wp.int32)):
    e = wp.tid()
    if mask[e] != 0:
        work[e] = live[e]


_LATCH_ALL = {wp.float32: _latch_all_f32_k, wp.int32: _latch_all_i32_k}
_LATCH_MASKED = {wp.float32: _latch_masked_f32_k, wp.int32: _latch_masked_i32_k}
