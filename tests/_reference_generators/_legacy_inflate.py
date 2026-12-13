"""PR9 reference inflation composition (``RelaxScratch``, ``InflateScratch``,
``_Scratch``, ``_inflate_warp_alloc``, ``_inflate_warp``).

Test-only byte-identity reference for parity tests.
"""
from __future__ import annotations

import warp as wp

from track_gen._kernels import warp_zprofile
from track_gen._kernels.warp_pipeline import (
    _arclength,
    _initialize,
    _lift_track_k,
    _lift_track_zvar_k,
    _resample_uniform,
    _track_frames3_k,
    _winding,
    frame_curvature,
    offset,
    validity_inplace,
)
from track_gen.exec.context import LaunchContext, resolve as _resolve_ctx
from track_gen.ops.fill import _fill_f32_k as _width_fill, _fill_i32_k as _count_fill
from track_gen.pipeline._binding import _StageGenerator
from track_gen.plugin.stage import _is_stage
from track_gen.results import Layout, Track

__all__ = [
    "InflateScratch",
    "RelaxScratch",
    "_Scratch",
    "_fill_knot_scratch",
    "_inflate_warp",
    "_inflate_warp_alloc",
    "_registered_generator_spec",
    "_reject_stage_class",
]


class RelaxScratch:
    """Pre-allocated relaxation buffers (band/L0 setup + XPBD solve) for reference tests."""

    __slots__ = (
        "relaxed", "band", "L0", "xpbd_db", "cheb_prev",
        "sep_cache_idx", "sep_cache_count", "sep_cache_overflow",
    )

    def __init__(
        self,
        relaxed: "wp.array",
        band: "wp.array",
        L0: "wp.array",
        xpbd_db: "wp.array",
        cheb_prev: "wp.array | None" = None,
        sep_cache_idx: "wp.array | None" = None,
        sep_cache_count: "wp.array | None" = None,
        sep_cache_overflow: "wp.array | None" = None,
    ) -> None:
        self.relaxed = relaxed
        self.band = band
        self.L0 = L0
        self.xpbd_db = xpbd_db
        self.cheb_prev = cheb_prev
        self.sep_cache_idx = sep_cache_idx
        self.sep_cache_count = sep_cache_count
        self.sep_cache_overflow = sep_cache_overflow


class InflateScratch:
    """Pre-allocated inflation buffers (offset / frame-curvature / validity) for reference tests."""

    __slots__ = ("area_a", "area_b", "kappa", "w",
                 "out2", "ctr2", "inn2", "tan2", "nrm2", "z",
                 "knot_cum", "knot_count", "knot_z", "z_dyn", "fail", "hw_out")

    def __init__(
        self,
        area_a: "wp.array",
        area_b: "wp.array",
        kappa: "wp.array",
        w: "wp.array",
        out2: "wp.array | None" = None,
        ctr2: "wp.array | None" = None,
        inn2: "wp.array | None" = None,
        tan2: "wp.array | None" = None,
        nrm2: "wp.array | None" = None,
        z: "wp.array | None" = None,
        knot_cum: "wp.array | None" = None,
        knot_count: "wp.array | None" = None,
        knot_z: "wp.array | None" = None,
        fail: "wp.array | None" = None,
        hw_out: "wp.array | None" = None,
    ) -> None:
        self.area_a = area_a
        self.area_b = area_b
        self.kappa = kappa
        self.w = w
        self.out2 = out2
        self.ctr2 = ctr2
        self.inn2 = inn2
        self.tan2 = tan2
        self.nrm2 = nrm2
        self.z = z
        self.knot_cum = knot_cum
        self.knot_count = knot_count
        self.knot_z = knot_z
        self.z_dyn = None
        if fail is None and isinstance(area_a, wp.array):
            fail = wp.empty(area_a.shape[0], dtype=wp.int32, device=area_a.device)
        self.fail = fail
        self.hw_out = hw_out


class _Scratch:
    """Per-concern scratch groups for the in-place pipeline, composed in one holder.

    The PR9 composition's scratch (:func:`_inflate_warp_alloc`). ``TrackGenerator._scratch``
    is a ``_Scratch`` VIEW whose attributes alias its pipeline Program's channel versions
    and stage scratch (``track_gen.pipeline.legacy._scratch_view``), so the names below
    keep their meaning and the frozen PR9 composition in ``tests/_reference_generators``
    still runs on it.
    """

    __slots__ = (
        "generator_spec", "gen", "relax", "inflate",
        "gen_centerline", "gen_valid",
        "cs_center", "cs_seg", "cs_s", "count",
    )

    def __init__(
        self,
        inflate: "InflateScratch",
        generator_spec=None,
        gen: "object | None" = None,
        relax: "RelaxScratch | None" = None,
        gen_centerline: "wp.array | None" = None,
        gen_valid: "wp.array | None" = None,
        cs_center: "wp.array | None" = None,
        cs_seg: "wp.array | None" = None,
        cs_s: "wp.array | None" = None,
        count: "wp.array | None" = None,
    ) -> None:
        self.generator_spec = generator_spec
        self.gen = gen
        self.relax = relax
        self.inflate = inflate
        self.gen_centerline = gen_centerline
        self.gen_valid = gen_valid
        self.cs_center = cs_center
        self.cs_seg = cs_seg
        self.cs_s = cs_s
        self.count = count


def _fill_knot_scratch(stag, config, num_envs, device) -> None:
    """Attach knot-stage scratch to ``stag`` when the profile is knot-based."""
    if stag.z_dyn is None:
        stag.z_dyn = {
            name: wp.full(num_envs, float(getattr(config, name)), dtype=wp.float32,
                          device=device)
            for name in warp_zprofile._DYNAMIC.get(config.z_profile, ())
        }
    if (str(getattr(config, "z_profile", "flat")) in ("uniform", "random_walk")
            and stag.knot_cum is None):
        stag.knot_cum, stag.knot_count, stag.knot_z = \
            warp_zprofile.alloc_knot_scratch(
                num_envs, int(config.z_control_points), device)


def _registered_generator_spec(config):
    """Resolve the reference generator spec for the private reference composition."""
    from tests._reference_generators import spec
    return spec(config.generator)


def _reject_stage_class(generator_spec) -> None:
    """A registered Stage CLASS runs only through TrackGenerator (which adapts it);
    the private helpers would otherwise call a missing ``alloc_scratch``/``generate``."""
    if _is_stage(generator_spec):
        raise TypeError(
            f"Stage generators run through TrackGenerator: {generator_spec.__name__} "
            f"cannot be passed to the private pipeline helpers")


def _inflate_warp_alloc(config, generator_spec=None, *, seed=None):
    """Allocate a Track with pre-sized wp.array buffers and the PR9 composite scratch."""
    _initialize()
    E = int(config.num_envs)
    n_max = int(config.N_max)
    dev = str(config.device)
    flat = E * n_max
    track = Track(
        outer=wp.empty(flat, dtype=wp.vec3f, device=dev),
        center=wp.empty(flat, dtype=wp.vec3f, device=dev),
        inner=wp.empty(flat, dtype=wp.vec3f, device=dev),
        tangent=wp.empty(flat, dtype=wp.vec3f, device=dev),
        normal=wp.empty(flat, dtype=wp.vec3f, device=dev),
        arclen=wp.empty(flat, dtype=wp.float32, device=dev),
        length=wp.empty(E, dtype=wp.float32, device=dev),
        valid=wp.empty(E, dtype=wp.int32, device=dev),
        count=wp.empty(E, dtype=wp.int32, device=dev),
        winding=wp.empty(E, dtype=wp.float32, device=dev),
        truncated=wp.zeros(E, dtype=wp.int32, device=dev),
        generation=wp.zeros(E, dtype=wp.int32, device=dev),
        fail_mask=wp.zeros(E, dtype=wp.int32, device=dev),
        layout=Layout(E, n_max, dev),
        half_width=wp.empty(flat, dtype=wp.float32, device=dev),
    )
    if generator_spec is None:
        generator_spec = _registered_generator_spec(config)
    _reject_stage_class(generator_spec)
    if isinstance(generator_spec, _StageGenerator):
        N_gen = int(generator_spec.raw_points)
        gen_centerline = wp.empty(E * N_gen, dtype=wp.vec2f, device=dev)
        gen_valid = wp.empty(E, dtype=wp.int32, device=dev)
        if seed is None:
            seed = wp.empty(E, dtype=wp.int32, device=dev)
        gen = generator_spec.build(seed=seed, out_xy=gen_centerline, out_valid=gen_valid)
    else:
        gen = generator_spec.alloc_scratch(config)
        N_gen = int(config.num_points)
        gen_centerline = wp.empty(E * N_gen, dtype=wp.vec2f, device=dev)
        gen_valid = wp.empty(E, dtype=wp.int32, device=dev)
    sep_cache_slots = max(0, int(getattr(config, "relax_sep_cache_slots", 0)))
    if sep_cache_slots > 0:
        sep_cache_idx = wp.empty(flat * sep_cache_slots, dtype=wp.int32, device=dev)
        sep_cache_count = wp.empty(flat, dtype=wp.int32, device=dev)
        sep_cache_overflow = wp.empty(1, dtype=wp.int32, device=dev)
    else:
        sep_cache_idx = None
        sep_cache_count = None
        sep_cache_overflow = None
    if str(getattr(config, "relax_accel", "none")) == "chebyshev":
        cheb_prev = wp.empty(flat, dtype=wp.vec2f, device=dev)
    else:
        cheb_prev = None
    relax = RelaxScratch(
        relaxed=wp.empty(flat, dtype=wp.vec2f, device=dev),
        band=wp.empty(E, dtype=wp.int32, device=dev),
        L0=wp.empty(E, dtype=wp.float32, device=dev),
        xpbd_db=wp.empty(flat, dtype=wp.vec2f, device=dev),
        cheb_prev=cheb_prev,
        sep_cache_idx=sep_cache_idx,
        sep_cache_count=sep_cache_count,
        sep_cache_overflow=sep_cache_overflow,
    )
    inflate = InflateScratch(
        area_a=wp.zeros(E, dtype=wp.float32, device=dev),
        area_b=wp.zeros(E, dtype=wp.float32, device=dev),
        kappa=wp.empty(flat, dtype=wp.float32, device=dev),
        w=wp.empty(flat, dtype=wp.float32, device=dev),
        out2=wp.empty(flat, dtype=wp.vec2f, device=dev),
        ctr2=wp.empty(flat, dtype=wp.vec2f, device=dev),
        inn2=wp.empty(flat, dtype=wp.vec2f, device=dev),
        tan2=wp.empty(flat, dtype=wp.vec2f, device=dev),
        nrm2=wp.empty(flat, dtype=wp.vec2f, device=dev),
        z=wp.zeros(flat, dtype=wp.float32, device=dev),
        fail=track.fail_mask,
        hw_out=track.half_width,
    )
    _fill_knot_scratch(inflate, config, E, dev)
    scratch = _Scratch(
        inflate=inflate, generator_spec=generator_spec, gen=gen, relax=relax,
        gen_centerline=gen_centerline,
        gen_valid=gen_valid,
        cs_center=wp.empty(flat, dtype=wp.vec2f, device=dev),
        cs_seg=wp.empty(E * max(n_max, N_gen), dtype=wp.float32, device=dev),
        cs_s=wp.empty(E * (max(n_max, N_gen) + 1), dtype=wp.float32, device=dev),
        count=wp.empty(E, dtype=wp.int32, device=dev),
    )
    return track, scratch


def _inflate_warp(center, config, out=None,
                  valid: "wp.array | None" = None,
                  count: "wp.array | None" = None,
                  scratch: "_Scratch | None" = None,
                  seeds: "wp.array | None" = None,
                  truncated: "wp.array | None" = None,
                  ctx: "LaunchContext | None" = None):
    """Pure-Warp inflation: resample -> frame -> offset -> z-profile -> validity -> lift."""
    _initialize()

    _z_profile = str(getattr(config, "z_profile", "flat"))
    if _z_profile != "flat" and seeds is None:
        raise ValueError(
            "z_profile != 'flat' requires seeds= (the standalone inflate path is "
            "flat-only otherwise)"
        )

    if count is not None:
        E = count.shape[0]
    else:
        if out is not None:
            E = out.valid.shape[0]
        else:
            n_pts = int(config.num_points)
            E = center.shape[0] // n_pts

    n_max = center.shape[0] // E
    dev = str(center.device)
    ctx = _resolve_ctx(ctx, dev)
    hw = float(config.half_width)
    flat = E * n_max

    if out is None:
        out = Track(
            outer=wp.empty(flat, dtype=wp.vec3f, device=dev),
            center=wp.empty(flat, dtype=wp.vec3f, device=dev),
            inner=wp.empty(flat, dtype=wp.vec3f, device=dev),
            tangent=wp.empty(flat, dtype=wp.vec3f, device=dev),
            normal=wp.empty(flat, dtype=wp.vec3f, device=dev),
            arclen=wp.empty(flat, dtype=wp.float32, device=dev),
            length=wp.empty(E, dtype=wp.float32, device=dev),
            valid=wp.empty(E, dtype=wp.int32, device=dev),
            count=wp.empty(E, dtype=wp.int32, device=dev),
            winding=wp.empty(E, dtype=wp.float32, device=dev),
            truncated=(truncated if truncated is not None else
                       wp.zeros(E, dtype=wp.int32, device=dev)),
            generation=wp.zeros(E, dtype=wp.int32, device=dev),
            fail_mask=wp.zeros(E, dtype=wp.int32, device=dev),
            half_width=wp.empty(flat, dtype=wp.float32, device=dev),
            layout=Layout(E, n_max, dev),
        )
        if scratch is None:
            scratch = _Scratch(
                inflate=InflateScratch(
                    area_a=wp.zeros(E, dtype=wp.float32, device=dev),
                    area_b=wp.zeros(E, dtype=wp.float32, device=dev),
                    kappa=wp.empty(flat, dtype=wp.float32, device=dev),
                    w=wp.empty(flat, dtype=wp.float32, device=dev),
                    out2=wp.empty(flat, dtype=wp.vec2f, device=dev),
                    ctr2=wp.empty(flat, dtype=wp.vec2f, device=dev),
                    inn2=wp.empty(flat, dtype=wp.vec2f, device=dev),
                    tan2=wp.empty(flat, dtype=wp.vec2f, device=dev),
                    nrm2=wp.empty(flat, dtype=wp.vec2f, device=dev),
                    z=wp.empty(flat, dtype=wp.float32, device=dev),
                ),
            )
            ctx.fill(scratch.inflate.z, 0.0)
    else:
        assert scratch is not None, (
            "_inflate_warp(out=...) requires a pre-allocated scratch=_Scratch(...) "
            "(zero-allocation contract); pass scratch alongside out."
        )

    stag = scratch.inflate
    stag.fail = out.fail_mask
    stag.hw_out = out.half_width
    if truncated is None:
        ctx.fill(out.truncated, 0)
    elif truncated is not out.truncated:
        ctx.copy(out.truncated, truncated)
    if stag.ctr2 is None:
        stag.out2 = wp.empty(flat, dtype=wp.vec2f, device=dev)
        stag.ctr2 = wp.empty(flat, dtype=wp.vec2f, device=dev)
        stag.inn2 = wp.empty(flat, dtype=wp.vec2f, device=dev)
        stag.tan2 = wp.empty(flat, dtype=wp.vec2f, device=dev)
        stag.nrm2 = wp.empty(flat, dtype=wp.vec2f, device=dev)
    if stag.z is None:
        stag.z = wp.empty(flat, dtype=wp.float32, device=dev)
        ctx.fill(stag.z, 0.0)
    if stag.z_dyn is None or (_z_profile in ("uniform", "random_walk")
                              and stag.knot_cum is None):
        _fill_knot_scratch(stag, config, E, dev)

    if scratch.cs_seg is not None and scratch.cs_s is not None:
        rs_seg_wp = scratch.cs_seg
        rs_s_wp = scratch.cs_s
    else:
        rs_seg_wp = None
        rs_s_wp = None

    if count is None:
        assert n_max == int(config.num_points), "center N must equal config.num_points"
        N = n_max

        cnt_wp = wp.empty(E, dtype=wp.int32, device=dev)
        ctx.launch(_count_fill, E, [cnt_wp, N])

        _resample_uniform(center, stag.ctr2, N, cnt_wp,
                          seg_wp=rs_seg_wp, s_wp=rs_s_wp, device=dev, ctx=ctx)
        ctx.sync()

        ctx.launch(_width_fill, flat, [stag.w, hw])
        ctx.launch(_count_fill, E, [out.count, N])
    else:
        cnt_wp = count

        _resample_uniform(center, stag.ctr2, n_max, cnt_wp,
                          seg_wp=rs_seg_wp, s_wp=rs_s_wp, device=dev, ctx=ctx)
        ctx.sync()

        ctx.launch(_width_fill, flat, [stag.w, hw])
        ctx.copy(out.count, cnt_wp)

    frame_curvature(stag.ctr2, stag.tan2, stag.nrm2, stag.kappa, cnt_wp, ctx=ctx)
    _arclength(stag.ctr2, out.arclen, out.length, cnt_wp, ctx=ctx)
    _winding(stag.ctr2, out.winding, cnt_wp, ctx=ctx)
    offset(stag.ctr2, stag.nrm2, hw, stag.out2, stag.inn2,
           stag.area_a, stag.area_b, cnt_wp, ctx=ctx,
           hw_out=getattr(stag, "hw_out", None))

    _is_flat = _z_profile == "flat"
    if _z_profile in ("uniform", "random_walk"):
        warp_zprofile._apply_z_profile_knots(
            config, seeds, cnt_wp, n_max, out.arclen, out.length,
            stag.knot_cum, stag.knot_count, stag.knot_z, stag.z, ctx, stag.z_dyn)
    elif not _is_flat:
        warp_zprofile._apply_z_profile(
            config, seeds, cnt_wp, n_max, out.arclen, out.length, stag.z, ctx, stag.z_dyn)

    if valid is not None:
        gv_wp = valid
    else:
        gv_wp = wp.empty(E, dtype=wp.int32, device=dev)
        ctx.launch(_count_fill, E, [gv_wp, 1])

    _bc = getattr(config, "validity_border_check", False)
    has_border = 1 if _bc else 0

    validity_inplace(stag.ctr2, stag.w, cnt_wp, gv_wp,
                     stag.out2, stag.inn2, has_border, n_max, stag.z,
                     out.valid, config, truncated_wp=out.truncated, ctx=ctx,
                     fail_wp=stag.fail)

    if _is_flat:
        ctx.launch(_lift_track_k, flat,
                   [stag.out2, stag.ctr2, stag.inn2, stag.tan2, stag.nrm2,
                    float(config.z_base),
                    out.outer, out.center, out.inner, out.tangent,
                    out.normal])
    else:
        ctx.launch(_lift_track_zvar_k, flat,
                   [stag.out2, stag.ctr2, stag.inn2, stag.nrm2, stag.z,
                    out.outer, out.center, out.inner, out.normal])
        ctx.launch(_track_frames3_k, E,
                   [out.center, cnt_wp, n_max,
                    out.tangent, out.arclen, out.length])
    ctx.sync()

    return out
