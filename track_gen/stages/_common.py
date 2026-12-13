"""Shared base class and resample-carry helpers for built-in track and gate stages."""
from __future__ import annotations

import warp as wp

from ..ops import resample as _ops_resample
from ..ops.fill import fill as _fill
from ..plugin.stage import CaptureClass, Stage

__all__ = ["_Builtin", "_carry_ops", "_tables"]


class _Builtin(Stage):
    """Base of the built-in non-generator stages (STATIC, no ``output``)."""

    capture = CaptureClass.STATIC
    output = None


def _tables(b, n_out: int, n_src: int):
    """A carrier's resample tables (scratch ``tables.i0`` / ``tables.i1`` /
    ``tables.frac``), initialised to the sentinel at build."""
    i0 = b._scratch_full("tables.i0", -1, wp.int32, n_out)
    i1 = b._scratch_full("tables.i1", -1, wp.int32, n_out)
    frac = b._scratch_full("tables.frac", float("nan"), wp.float32, n_out)
    return _ops_resample.ResampleTables(i0, i1, frac, n_src)


def _carry_ops(b, carried, tables, per: str) -> list:
    """``enqueue`` callables of a carrier's families, in order: a constant family's
    fill (``_fill_f32_k``, the image declared constant by the plan), else one
    ``resample_channels`` carry through ``tables``. Pairs validated here, once."""
    ops = []
    for c in carried:
        src = b.read(c.src_port)
        dst = b.write(c.dst_port, c.dtype, per=per)
        if c.constant is not None:
            value, n = float(c.constant), int(dst.shape[0])

            def fill(ctx, dst=dst, value=value, n=n):
                _fill(ctx, dst, value)
            ops.append(fill)
            continue
        kernel = _ops_resample._carry_kernel(c.interp, c.dtype)
        if src.shape[0] != tables.n_src or dst.shape[0] != tables.i0.shape[0]:
            raise ValueError(f"stage {b.stage_id!r}: carrying {c.src} -> {c.dst}: the "
                             f"source / output lengths do not match the tables")

        def carry(ctx, src=src, dst=dst, kernel=kernel):
            _ops_resample._carry_launch(ctx, tables, src, dst, kernel)
        ops.append(carry)
    return ops
