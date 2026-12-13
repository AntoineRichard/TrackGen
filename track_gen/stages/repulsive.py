"""Built-in post-validity stage for Repulsive's finished-road barrier check."""
from __future__ import annotations

from types import MappingProxyType

import warp as wp

from .._kernels.repulsive_clearance import RepulsiveBarriers, finished_band_validity_out_of_place
from ..plugin.params import NoParams
from ..plugin.stage import _PostValidityContract
from ._common import _Builtin

__all__ = ["CATALOGUE_STAGES", "RepulsiveBarriersValidity"]


class RepulsiveBarriersValidity(_Builtin):
    """``post_validity.repulsive_barriers``: exact finite-width barrier check on the
    final offset band after ``validity.default``.

    Rewrites both ``track.valid`` and ``valid.fail`` out-of-place (preserving bits 0-7
    from ``validity.default`` and ORing bits 8-9 for disc/wall violations), so
    ``Track.valid`` exports directly without an extra derive launch.
    """

    kind = "post_validity"
    name = "repulsive_barriers"
    Params = NoParams
    _private_channels = MappingProxyType({
        "gen.repulsive.barriers": (RepulsiveBarriers, "env"),
    })
    reads = {
        "outer": "band.outer2",
        "inner": "band.inner2",
        "count": "cl.count",
        "barriers": "gen.repulsive.barriers",
        "valid": "track.valid",
        "fail": "valid.fail",
    }
    writes = {
        "valid": "track.valid",
        "fail": "valid.fail",
    }
    _post_validity_contract = _PostValidityContract(
        required_channel="gen.repulsive.barriers",
        single_writer_channel=True,
        locked_read_ports=MappingProxyType({
            "outer": "band.outer2",
            "inner": "band.inner2",
            "count": "cl.count",
            "barriers": "gen.repulsive.barriers",
            "valid": "track.valid",
            "fail": "valid.fail",
        }),
        frozen_channels_after=frozenset({
            "cl.xy",
            "cl.count",
            "cl.half_width",
            "band.outer2",
            "band.inner2",
        }),
        required_lift_sources=MappingProxyType({
            "track.outer": ("outer", "band.outer2"),
            "track.inner": ("inner", "band.inner2"),
        }),
    )

    def build(self, b, p):
        S = int(b.layout.stride)
        outer2 = b.read("outer")
        inner2 = b.read("inner")
        count = b.read("count")
        barriers = b.read("barriers")
        valid_in = b.read("valid")
        fail_in = b.read("fail")
        valid_out = b.write("valid", wp.int32)
        fail_out = b.write("fail", wp.int32)
        b._reserve_fail_bits({"repulsive_disc": 8, "repulsive_wall": 9})

        def enqueue(ctx):
            finished_band_validity_out_of_place(
                ctx, outer2, inner2, count, barriers, S,
                valid_in, fail_in, valid_out, fail_out,
            )
        return enqueue


CATALOGUE_STAGES = (RepulsiveBarriersValidity,)
