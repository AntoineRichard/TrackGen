"""Pure-Warp track-generation pipeline kernels.

Every pipeline stage (generation, resample, relax, inflate) is expressed as Warp
kernels that run on BOTH the Warp ``cpu`` device (tests/CI, GPU-free) and ``cuda``
(production). The whole pipeline is graph-capturable on CUDA. During the port each
kernel is verified ``allclose`` against the oracle.

Convention: one thread per output element; flat arrays ``[E*N]`` of ``wp.vec2f`` and
``[E]`` per-env scalars; env index ``e = tid // N``.

Every wrapper emits its device work through a ``track_gen.exec.LaunchContext``
(``ctx=``): one device, one explicit stream, so a call records into a caller's CUDA
graph on that stream. ``ctx=None`` resolves the ambient context first (set by an
enclosing ``LaunchContext.scope()``, e.g. around a legacy generator plugin), then the
device's stream per ``track_gen.exec``.
"""
from __future__ import annotations

import math

from . import warp_relax  # pure-Warp XPBD setup + solve (cpu+cuda); part of the pure-Warp impl
# _separation_band is defined in warp_relax (relaxation owns the band definition); it is
# imported into this module's namespace so the _validity_k kernel can resolve the @wp.func.
from .warp_relax import _separation_band  # noqa: F401  (used inside _validity_k)

import warp as wp

from ..exec.context import LaunchContext, resolve as _resolve_ctx
# The shared primitives live in the public track_gen.ops; the legacy wrappers below keep
# their names/signatures and delegate to the ops' private launchers. The device
# functions/kernels are re-imported under their historical names so _validity_k resolves
# them and legacy plugins can keep using _pipe._ccw / _pipe._count_fill / _pipe._thickness_k.
from ..ops import resample as _ops_resample
from ..ops.check import check_array as _check_array
from ..ops.fill import _fill_f32_k as _width_fill, _fill_i32_k as _count_fill
from ..ops import geometry as _geometry_ops
# _init/_sync are the shared runtime helpers. Wrappers call ctx.sync() after their
# launches; it is a debug-only no-op unless TRACKGEN_DEBUG_SYNC=1 (see runtime._sync), so
# every wrapper is host-sync-free and safe to record into a caller's CUDA graph. The names
# stay importable from here because generator plugins call _pipe._initialize() / _pipe._sync().
from .runtime import _init as _initialize


@wp.kernel
def _offset_build_k(
    center: wp.array(dtype=wp.vec2f),
    Nrm: wp.array(dtype=wp.vec2f),
    half_width: float,
    n_max: int,
    area_a: wp.array(dtype=wp.float32),
    area_b: wp.array(dtype=wp.float32),
    count: wp.array(dtype=wp.int32),
):
    # One thread per point t.  e = env index, i = point-within-env index.
    # Accumulates the per-env signed shoelace cross-product terms for
    # candidate polygons a (center + hw*Nrm) and b (center - hw*Nrm) via
    # atomic adds.  area_a/area_b must be zero-initialised before launch.
    # Padding threads (i >= count[e]) add nothing to the accumulators.
    t = wp.tid()
    e = t // n_max
    i = t % n_max
    b_base = e * n_max

    # Guard: padding threads contribute nothing to the shoelace accumulation.
    if i >= count[e]:
        return

    # Offset points at this thread's index.
    ct = center[t]
    nt = Nrm[t]
    at = ct + half_width * nt
    bt = ct - half_width * nt

    # Offset points at the NEXT index (wraps within the real loop).
    next_idx = b_base + (i + 1) % count[e]
    cn = center[next_idx]
    nn = Nrm[next_idx]
    an = cn + half_width * nn
    bn = cn - half_width * nn

    # Shoelace edge contribution: x_i * y_{i+1} - x_{i+1} * y_i
    cross_a = at[0] * an[1] - an[0] * at[1]
    cross_b = bt[0] * bn[1] - bn[0] * bt[1]
    wp.atomic_add(area_a, e, 0.5 * cross_a)
    wp.atomic_add(area_b, e, 0.5 * cross_b)

@wp.kernel
def _offset_assign_k(
    center: wp.array(dtype=wp.vec2f),
    Nrm: wp.array(dtype=wp.vec2f),
    half_width: float,
    n_max: int,
    area_a: wp.array(dtype=wp.float32),
    area_b: wp.array(dtype=wp.float32),
    outer: wp.array(dtype=wp.vec2f),
    inner: wp.array(dtype=wp.vec2f),
    count: wp.array(dtype=wp.int32),
    hw_out: wp.array(dtype=wp.float32),
):
    # One thread per point t.  Recompute a[t], b[t] (cheap), then assign
    # outer/inner based on which candidate has the larger |signed area|.
    # Padding threads (i >= count[e]) write NaN to outer/inner and return.
    # hw_out (roadmap PR13a, Track.half_width): stored only when it is non-empty (a null
    # array, passed as None, stores nothing): half_width on real points, NaN padding.
    t = wp.tid()
    e = t // n_max
    i = t % n_max
    store = hw_out.shape[0] > 0

    # Guard: padding threads write NaN.
    if i >= count[e]:
        nan_val = wp.vec2f(wp.nan, wp.nan)
        outer[t] = nan_val
        inner[t] = nan_val
        if store:
            hw_out[t] = wp.nan
        return

    ct = center[t]
    nt = Nrm[t]
    at = ct + half_width * nt
    bt = ct - half_width * nt
    aa = wp.abs(area_a[e])
    ab = wp.abs(area_b[e])
    if aa >= ab:
        outer[t] = at
        inner[t] = bt
    else:
        outer[t] = bt
        inner[t] = at
    if store:
        hw_out[t] = half_width

@wp.kernel
def _frame_k(c: wp.array(dtype=wp.vec2f), n_max: int,
             T: wp.array(dtype=wp.vec2f), Nrm: wp.array(dtype=wp.vec2f),
             kappa: wp.array(dtype=wp.float32),
             count: wp.array(dtype=wp.int32)):
    # Per closed-loop point: central-difference unit tangent, left-normal, and
    # non-negative Menger curvature. Matches geometry.tangents_normals + menger_curvature.
    # Padding threads (i >= count[e]) write NaN and return.
    t = wp.tid()
    e = t // n_max
    i = t % n_max
    b = e * n_max

    # Guard: padding threads write NaN to all outputs and return.
    if i >= count[e]:
        nan_val = wp.vec2f(wp.nan, wp.nan)
        T[t] = nan_val
        Nrm[t] = nan_val
        kappa[t] = wp.nan
        return

    real_n = count[e]
    xp = c[b + (i + real_n - 1) % real_n]
    xc = c[t]
    xn = c[b + (i + 1) % real_n]
    d = xn - xp
    inv = 1.0 / wp.max(wp.length(d), 1.0e-8)   # safe_normalize floor
    tan = d * inv
    T[t] = tan
    Nrm[t] = wp.vec2f(-tan[1], tan[0])
    a = xc - xp
    bb = xn - xc
    cc = xn - xp
    cross = a[0] * bb[1] - a[1] * bb[0]
    area = 0.5 * wp.abs(cross)
    denom = wp.max(wp.length(a) * wp.length(bb) * wp.length(cc), 1.0e-12)
    kappa[t] = 4.0 * area / denom

@wp.kernel
def _validity_k(
    center: wp.array(dtype=wp.vec2f),
    w: wp.array(dtype=wp.float32),
    count: wp.array(dtype=wp.int32),
    gen_valid: wp.array(dtype=wp.int32),
    outer: wp.array(dtype=wp.vec2f),
    inner: wp.array(dtype=wp.vec2f),
    has_border: int,
    n_max: int,
    half_width: float,
    turning_tol: float,
    w_floor: float,
    relax_tol: float,
    z: wp.array(dtype=wp.float32),
    z_valid_grade: float,
    truncated: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.int32),
    fail: wp.array(dtype=wp.int32),
):
    # One thread per env e. Fuses inflation._validity_stage entirely in-kernel:
    # gen_valid AND turning AND width-floor AND no-NaN AND thickness AND border-simple
    # AND not-truncated.
    # All sub-results are 0/1 int flags (Warp can't AND Python bools in dynamic loops).
    # count[e] real points; NaN padding beyond is ignored in all sub-checks.
    # fail[e]: one bit per failed sub-check (track_gen.stages.channels.BUILTIN_FAIL_BITS:
    # 0 generator, 1 turning, 2 finite, 3 thickness, 4 w_floor, 5 border, 6 grade,
    # 7 truncation). Every sub-flag is 0/1, so out[e] == 1 iff fail[e] == 0.
    e = wp.tid()
    cnt = count[e]
    base = e * n_max

    if cnt == 0:
        out[e] = 0
        f0 = int(2)                  # bit 1 'turning': an empty loop has turning number 0
        if gen_valid[e] == 0:
            f0 = f0 | 1              # bit 0 'generator'
        if truncated[e] != 0:
            f0 = f0 | 128            # bit 7 'truncation'
        fail[e] = f0
        return

    # --- turning (over cnt real points only) ---
    turn = _geometry_ops._turning_func(center, base, cnt)
    turn_ok = int(0)
    if wp.abs(wp.abs(turn) - 2.0 * wp.pi) <= turning_tol:
        turn_ok = int(1)

    # --- real-point mask (i < cnt): width floor + no NaN over real points ---
    w_ok = int(1)
    no_nan = int(1)
    for i in range(cnt):
        if not (w[base + i] > w_floor):
            w_ok = int(0)
        ci = center[base + i]
        if not (wp.isfinite(ci[0]) and wp.isfinite(ci[1])):
            no_nan = int(0)

    # --- separation band from the mean segment length (perimeter over cnt real pts) ---
    peri = float(0.0)
    for i in range(cnt):
        peri += wp.length(center[base + (i + 1) % cnt] - center[base + i])
    band = _separation_band(peri / float(cnt), 2.0 * half_width)

    # --- thickness gate (over cnt real points only) ---
    th = _geometry_ops._thickness_func(center, base, cnt, band)
    th_ok = int(0)
    if th >= (1.0 - relax_tol) * half_width:
        th_ok = int(1)

    # --- border self-intersection gate (skipped when has_border == 0; cnt real pts) ---
    border_ok = int(1)
    if has_border == 1:
        cross = _geometry_ops._self_intersections_func(outer, base, cnt) + _geometry_ops._self_intersections_func(inner, base, cnt)
        if cross != 0:
            border_ok = int(0)

    # --- grade gate (2.5D): reject any segment whose vertical rise over plan-view
    # run exceeds z_valid_grade. Skipped entirely when z_valid_grade <= 0 (flat
    # default) so z is read only when a grade cap is configured. z here is the
    # per-point altitude the profiler wrote; center is the 2D plan-view polyline. ---
    grade_ok = int(1)
    if z_valid_grade > 0.0:
        for i in range(cnt):
            j = i + 1
            if j == cnt:
                j = 0
            a = center[base + i]
            b = center[base + j]
            dx = b[0] - a[0]
            dy = b[1] - a[1]
            dxy = wp.sqrt(dx * dx + dy * dy)
            if wp.abs(z[base + j] - z[base + i]) > z_valid_grade * wp.max(dxy, 1.0e-9):
                grade_ok = int(0)

    # --- generation flag ---
    gv = int(0)
    if gen_valid[e] != 0:
        gv = int(1)

    # --- N_max truncation (fail closed: a clamped loop is a chord across the dropped arc) ---
    trunc_ok = int(1)
    if truncated[e] != 0:
        trunc_ok = int(0)

    out[e] = gv & turn_ok & w_ok & no_nan & th_ok & border_ok & grade_ok & trunc_ok

    f = int(0)
    if gv == 0:
        f = f | 1                    # 0 generator
    if turn_ok == 0:
        f = f | 2                    # 1 turning
    if no_nan == 0:
        f = f | 4                    # 2 finite
    if th_ok == 0:
        f = f | 8                    # 3 thickness
    if w_ok == 0:
        f = f | 16                   # 4 w_floor
    if border_ok == 0:
        f = f | 32                   # 5 border (only when has_border == 1)
    if grade_ok == 0:
        f = f | 64                   # 6 grade (only when z_valid_grade > 0)
    if trunc_ok == 0:
        f = f | 128                  # 7 truncation
    fail[e] = f

@wp.kernel
def _arclength_k(
    c: wp.array(dtype=wp.vec2f),
    n_max: int,
    count: wp.array(dtype=wp.int32),
    arclen: wp.array(dtype=wp.float32),
    length: wp.array(dtype=wp.float32),
):
    # One thread per env e. Count-aware arc length:
    # Only count[e] real points are used; padding slots i in [count[e], n_max) get NaN.
    # seg_len[i] = |c[b+(i+1)%count[e]] - c[b+i]| for i in [0, count[e]):
    #   i=count[e]-1 is the closing wrap segment (last real pt -> first pt).
    # arclen[b+i] = cumulative length BEFORE segment i (arclen[b+0]=0).
    # length[e] = full closed perimeter (all count[e] segments including wrap).
    # Running sum in float64 to limit accumulation drift.
    # PARITY: when count[e]==n_max for all e, bit-identical to the former fixed-N path.
    e = wp.tid()
    cn = count[e]
    b = e * n_max
    acc = wp.float64(0.0)
    for i in range(cn):
        arclen[b + i] = wp.float32(acc)            # arc length BEFORE segment i
        d = c[b + (i + 1) % cn] - c[b + i]
        acc = acc + wp.float64(wp.length(d))       # add segment i (i=cn-1 is the wrap)
    length[e] = wp.float32(acc)
    # NaN-pad slots beyond the real count
    for i in range(cn, n_max):
        arclen[b + i] = wp.nan

@wp.kernel
def _winding_k(
    c: wp.array(dtype=wp.vec2f),
    n_max: int,
    count: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.float32),
):
    # One thread per env e. Sign of the closed centerline's signed shoelace area:
    # +1.0 counter-clockwise, -1.0 clockwise, 0.0 degenerate (count < 3, zero area,
    # or any NaN point -> comparisons are false -> 0.0). Fixed launch, no host
    # branch -> safe inside a CUDA graph capture region.
    e = wp.tid()
    cn = count[e]
    b = e * n_max
    area2 = float(0.0)
    for i in range(cn):
        p = c[b + i]
        q = c[b + (i + 1) % cn]
        area2 = area2 + (p[0] * q[1] - q[0] * p[1])
    out[e] = wp.where(area2 > 0.0, 1.0, wp.where(area2 < 0.0, -1.0, 0.0))


def _check_hw_out(hw_out, out_outer) -> None:
    """The offset's optional ``hw_out`` argument is ``None`` or a
    float32 array of ``out_outer``'s length on its device: the kernel writes
    ``hw_out[t]`` for every ``t < len(out_outer)`` when it is non-empty."""
    if hw_out is not None:
        _check_array("hw_out", hw_out, (int(out_outer.shape[0]),), wp.float32,
                     out_outer.device)


def offset(center, Nrm, half_width, out_outer, out_inner, area_a, area_b, count,
           ctx: "LaunchContext | None" = None, hw_out: "wp.array | None" = None):
    """In-place: writes outer/inner into out_outer/out_inner (wp.array [E*n_max] vec2f),
    using area_a/area_b (wp.array [E] f32) scratch. All args are wp.array; nothing
    allocated. center/Nrm: wp.array [E*n_max] vec2f. count: wp.array [E] int32.
    half_width: float. n_max is inferred from out_outer.shape[0] // count.shape[0].

    Pure Warp (cpu+cuda); allclose to oracle to atol=1e-5.

    Args:
        ctx: optional track_gen.exec.LaunchContext; default resolves the
            device's stream (see track_gen.exec).
        hw_out: optional [E*n_max] float32 (``Track.half_width``):
            ``half_width`` on real points, NaN padding. ``None`` (default): nothing is
            stored and nothing allocated (a null array is passed to the kernel).

    Raises:
        ValueError: ``hw_out`` is not ``None`` and not a float32 array of
            ``out_outer``'s length on its device (host-side, before any launch).
    """
    _initialize()
    ctx = _resolve_ctx(ctx, str(out_outer.device))
    E = count.shape[0]
    flat = out_outer.shape[0]
    n_max = flat // E
    _check_hw_out(hw_out, out_outer)
    ctx.fill(area_a, 0.0)
    ctx.fill(area_b, 0.0)
    ctx.launch(_offset_build_k, flat,
               [center, Nrm, float(half_width), n_max, area_a, area_b, count])
    ctx.launch(_offset_assign_k, flat,
               [center, Nrm, float(half_width), n_max, area_a, area_b,
                out_outer, out_inner, count, hw_out])
    ctx.sync()


def frame_curvature(
    center_wp: "wp.array",
    out_T: "wp.array",
    out_Nrm: "wp.array",
    kappa_scratch: "wp.array",
    count_wp: "wp.array",
    ctx: "LaunchContext | None" = None,
):
    """In-place: writes T/Nrm into out_T/out_Nrm (wp.array [E*n_max] vec2f);
    kappa_scratch (wp.array [E*n_max] float32) receives kappa (unused by pipeline).
    All args are wp.array; nothing allocated. n_max inferred from out_T.shape[0]
    and count_wp.shape[0] (== E).

    Pure Warp (cpu+cuda); allclose to oracle to atol=1e-5.

    Args:
        ctx: optional track_gen.exec.LaunchContext; default resolves the
            device's stream (see track_gen.exec).
    """
    _initialize()
    ctx = _resolve_ctx(ctx, str(out_T.device))
    E = count_wp.shape[0]
    flat = out_T.shape[0]
    n_max = flat // E
    ctx.launch(_frame_k, flat,
               [center_wp, n_max, out_T, out_Nrm, kappa_scratch, count_wp])
    ctx.sync()


def _resample_uniform(
    center_wp: "wp.array",
    out_wp: "wp.array",
    n: int,
    count_wp: "wp.array",
    seg_wp: "wp.array | None" = None,
    s_wp: "wp.array | None" = None,
    device: str = "cpu",
    ctx: "LaunchContext | None" = None,
) -> None:
    """Arc-length-uniform resample of each closed loop to n points — in-place.

    Matches track_gen.relaxation._resample_uniform within FP tolerance (~1e-4).
    Two Warp kernels: scan (one thread per env, builds seg+cumulative s from points)
    then lookup (one thread per output point, linear-scan searchsorted + lerp).

    The owned pipeline path (``seg_wp`` and ``s_wp`` pre-allocated) is zero-alloc and
    safe inside a CUDA graph capture region. When ``seg_wp`` or ``s_wp`` is ``None``
    those arrays are allocated internally (not zero-alloc).

    Args:
        center_wp: [E*n_max] wp.vec2f flat input centerline.
        out_wp:    [E*n_max] wp.vec2f flat output buffer (written in-place).
        n:         output point count per env (== n_max, the buffer stride).
        count_wp:  [E] wp.int32 real point count per env.
        seg_wp:    [E*n_max] wp.float32 scan scratch (allocated internally if None).
        s_wp:      [E*(n_max+1)] wp.float32 scan scratch (allocated internally if None).
        device:    Warp device string (e.g. "cpu", "cuda:0").
        ctx: optional track_gen.exec.LaunchContext; default resolves the
            device's stream (see track_gen.exec).

    PARITY INVARIANT: count=full((E,), N) reproduces the former fixed-N behaviour
    bit-exactly.  Pure Warp (cpu+cuda), zero compute outside of Warp kernels.
    """
    _initialize()
    ctx = _resolve_ctx(ctx, device)
    E = count_wp.shape[0]
    n_max = n
    flat = E * n_max

    if seg_wp is None:
        seg_wp = wp.empty(flat, dtype=wp.float32, device=device)
    if s_wp is None:
        s_wp = wp.empty(E * (n_max + 1), dtype=wp.float32, device=device)

    _ops_resample._resample_uniform_launch(ctx, center_wp, count_wp, n_max, seg_wp, s_wp,
                                           out_wp)




def validity_inplace(
    center_wp: "wp.array",
    w_wp: "wp.array",
    count_wp: "wp.array",
    gen_valid_wp: "wp.array",
    outer_wp: "wp.array",
    inner_wp: "wp.array",
    has_border: int,
    n_max: int,
    z_wp: "wp.array",
    out_valid: "wp.array",
    config,
    truncated_wp: "wp.array | None" = None,
    ctx: "LaunchContext | None" = None,
    fail_wp: "wp.array | None" = None,
) -> None:
    """In-place validity gate: writes directly into out_valid ([E] int32 wp.array). Zero alloc
    when ``truncated_wp`` and ``fail_wp`` are provided.

    All arguments are wp.arrays. has_border=0 means the border self-intersection check is
    skipped (outer_wp/inner_wp are ignored by the kernel). n_max must be passed explicitly.

    Args:
        center_wp:    [E*n_max] vec2f resampled centerline (flat).
        w_wp:         [E*n_max] float32 per-point half-width (flat).
        count_wp:     [E] int32 real-point count per env.
        gen_valid_wp: [E] int32 generation flag (0/1).
        outer_wp:     [E*n_max] vec2f outer border (flat); ignored when has_border==0.
        inner_wp:     [E*n_max] vec2f inner border (flat); ignored when has_border==0.
        has_border:   int flag (1 -> run border self-intersection check, 0 -> skip).
        n_max:        int stride per env in the flat arrays.
        z_wp:         [E*n_max] float32 per-point altitude (flat); read only when
                      config.z_valid_grade > 0 (the grade gate), else ignored.
        out_valid:    [E] int32 wp.array to write into (e.g. out.valid).
        config:       TrackGenConfig (uses half_width, turning_tol, w_floor, relax_tol,
                      z_valid_grade).
        truncated_wp: [E] int32 N_max truncation flags from _resample_constant_spacing;
                      a flagged env is invalid. None -> no env is treated as truncated
                      (a zero buffer is allocated).
        ctx: optional track_gen.exec.LaunchContext; default resolves the
            device's stream (see track_gen.exec).
        fail_wp:      [E] int32 per-env fail bitmask to write (one bit per failed check,
                      ``track_gen.pipeline.BUILTIN_FAIL_BITS``; ``out_valid[e] == 1`` iff
                      ``fail_wp[e] == 0``). None -> a buffer is allocated (and dropped)
                      on every call: pass one to stay allocation-free (e.g. inside a
                      capture); ``_inflate_warp`` passes ``InflateScratch.fail``.
    """
    _initialize()
    ctx = _resolve_ctx(ctx, str(out_valid.device))
    E = count_wp.shape[0]
    if truncated_wp is None:
        truncated_wp = wp.empty(E, dtype=wp.int32, device=str(out_valid.device))
        ctx.fill(truncated_wp, 0)  # zeroed on ctx's stream (wp.zeros memsets the current one)
    if fail_wp is None:
        fail_wp = wp.empty(E, dtype=wp.int32, device=str(out_valid.device))
    ctx.launch(
        _validity_k, E,
        [
            center_wp, w_wp, count_wp, gen_valid_wp, outer_wp, inner_wp,
            int(has_border), int(n_max),
            float(config.half_width), float(config.turning_tol),
            float(config.w_floor), float(config.relax_tol),
            z_wp, float(config.z_valid_grade),
            truncated_wp,
            out_valid,
            fail_wp,
        ],
    )
    ctx.sync()


def _arclength(
    center_wp: "wp.array",
    out_arclen: "wp.array",
    out_length: "wp.array",
    count_wp: "wp.array",
    ctx: "LaunchContext | None" = None,
):
    """In-place: writes arclen into out_arclen (wp.array [E*n_max] float32) and
    total perimeter into out_length (wp.array [E] float32). All args are wp.array;
    nothing allocated. n_max inferred from out_arclen.shape[0] and count_wp.shape[0].

    Pure Warp (cpu+cuda); allclose to oracle to atol~1e-3 (float32 drift).

    Args:
        ctx: optional track_gen.exec.LaunchContext; default resolves the
            device's stream (see track_gen.exec).
    """
    _initialize()
    ctx = _resolve_ctx(ctx, str(out_arclen.device))
    E = count_wp.shape[0]
    flat = out_arclen.shape[0]
    n_max = flat // E
    ctx.launch(_arclength_k, E,
               [center_wp, n_max, count_wp, out_arclen, out_length])
    ctx.sync()


def _winding(
    center_wp: "wp.array",
    out_winding: "wp.array",
    count_wp: "wp.array",
    ctx: "LaunchContext | None" = None,
):
    """In-place: writes per-env signed loop winding (+1 CCW / -1 CW / 0 degenerate)
    into out_winding (wp.array [E] float32) from the sign of the centerline's signed
    area. All args are wp.array; nothing allocated. n_max inferred from
    center_wp.shape[0] and count_wp.shape[0].

    Fixed launch (no host branch) -> safe inside a CUDA graph capture region.

    Args:
        ctx: optional track_gen.exec.LaunchContext; default resolves the
            device's stream (see track_gen.exec).
    """
    _initialize()
    ctx = _resolve_ctx(ctx, str(out_winding.device))
    E = count_wp.shape[0]
    n_max = center_wp.shape[0] // E
    ctx.launch(_winding_k, E,
               [center_wp, n_max, count_wp, out_winding])
    ctx.sync()


class RelaxScratch:
    """Pre-allocated relaxation buffers (band/L0 setup + XPBD solve; warp_relax stage).

    relaxed:  [E*N_max] vec2f — xpbd_solve output / _resample_uniform input on the generate
              path (written by xpbd_solve, read-then-overwritten by _resample_uniform which
              writes directly into out.center).
    band:     [E] int32 — band_l0_inplace output (excluded-neighbour half-window).
    L0:       [E] float32 — band_l0_inplace output (rest segment length per env).
    xpbd_db:  [E*N_max] vec2f — xpbd_solve position ping-pong scratch.
    cheb_prev: [E*N_max] vec2f — xpbd_solve previous-iterate buffer for Chebyshev
              acceleration; None when relax_accel == "none".
    sep_cache_idx/count/overflow: optional fixed-size separation candidate cache.
    """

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
    """Pre-allocated inflation buffers (offset / frame-curvature / validity stages).

    area_a/area_b: [E] float32 accumulators for the offset shoelace kernel.
    kappa:         [E*N_max] float32 Menger curvature scratch for frame_curvature
                   (kappa is computed by the kernel but unused by the pipeline).
    w:             [E*N_max] float32 per-point half-width buffer for validity_inplace.
    out2/ctr2/inn2/tan2/nrm2: [E*N_max] vec2f staging buffers the 2D pipeline
                   kernels write; the final lift kernel copies them into the
                   public vec3f Track buffers with z = 0. None only on legacy
                   constructions that never reach _inflate_warp.
    z:             [E*N_max] float32 per-point altitude scratch for the 2.5D
                   elevation stage (written by warp_zprofile.apply_z_profile on
                   the non-flat path; zero-filled at alloc so the flat path and
                   the grade-validity check read zeros). None on legacy
                   constructions that never reach _inflate_warp.
    knot_cum/knot_count/knot_z: knot-stage scratch for the knot-based elevation
                   profiles ("uniform"/"random_walk"), from
                   warp_zprofile.alloc_knot_scratch: knot_cum/knot_z are
                   [E*z_control_points] float32 (knot arc positions and knot
                   altitudes), knot_count is [E] int32. None on the flat/noise
                   paths and on legacy constructions that never reach
                   _inflate_warp.
    fail:          [E] int32 per-env fail bitmask the validity gate writes
                   (``validity_inplace(fail_wp=)``). Allocated here (``[E]``, on
                   ``area_a``'s device) when not given, so ``_inflate_warp`` never
                   allocates it per call.
    hw_out:        [E*N_max] float32 ``Track.half_width`` the offset writes (roadmap
                   PR13a: half_width on real points, NaN padding). ``None`` (the
                   default, never allocated here): the offset stores nothing.
    """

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


@wp.kernel
def _lift_track_k(
    out2: wp.array(dtype=wp.vec2f), ctr2: wp.array(dtype=wp.vec2f),
    inn2: wp.array(dtype=wp.vec2f), tan2: wp.array(dtype=wp.vec2f),
    nrm2: wp.array(dtype=wp.vec2f),
    z_base: float,
    outer: wp.array(dtype=wp.vec3f), center: wp.array(dtype=wp.vec3f),
    inner: wp.array(dtype=wp.vec3f), tangent: wp.array(dtype=wp.vec3f),
    normal: wp.array(dtype=wp.vec3f),
):
    # Flat (constant-altitude) lift: every point gets the same z_base. Only
    # positions carry z; tangent/normal z stays 0.0. With z_base=0.0 (the flat
    # default) this writes 0.0 -> bit-identical to the legacy path.
    t = wp.tid()
    outer[t] = wp.vec3f(out2[t][0], out2[t][1], z_base)
    center[t] = wp.vec3f(ctr2[t][0], ctr2[t][1], z_base)
    inner[t] = wp.vec3f(inn2[t][0], inn2[t][1], z_base)
    tangent[t] = wp.vec3f(tan2[t][0], tan2[t][1], 0.0)
    normal[t] = wp.vec3f(nrm2[t][0], nrm2[t][1], 0.0)


@wp.kernel
def _lift_track_zvar_k(
    out2: wp.array(dtype=wp.vec2f), ctr2: wp.array(dtype=wp.vec2f),
    inn2: wp.array(dtype=wp.vec2f), nrm2: wp.array(dtype=wp.vec2f),
    z: wp.array(dtype=wp.float32),
    outer: wp.array(dtype=wp.vec3f), center: wp.array(dtype=wp.vec3f),
    inner: wp.array(dtype=wp.vec3f), normal: wp.array(dtype=wp.vec3f),
):
    # Level cross-sections: all three polylines share the centerline z.
    # tangent is NOT written here -- _track_frames3_k recomputes it in 3D.
    t = wp.tid()
    zt = z[t]
    outer[t] = wp.vec3f(out2[t][0], out2[t][1], zt)
    center[t] = wp.vec3f(ctr2[t][0], ctr2[t][1], zt)
    inner[t] = wp.vec3f(inn2[t][0], inn2[t][1], zt)
    normal[t] = wp.vec3f(nrm2[t][0], nrm2[t][1], 0.0)


@wp.kernel
def _track_frames3_k(
    center: wp.array(dtype=wp.vec3f),
    count: wp.array(dtype=wp.int32),
    n_max: int,
    tangent: wp.array(dtype=wp.vec3f),
    arclen: wp.array(dtype=wp.float32),
    length: wp.array(dtype=wp.float32),
):
    # Per-env serial recompute of tangent (3D central diff) + true 3D arc
    # length. Same work distribution as checkpoints/props per-env scans.
    # Mirrors course_line.py's _line_frames_k: real slots [0, m) get the
    # central-diff tangent + cumulative arclen; padding slots [m, n_max) are
    # NaN-filled (per the Track.tangent/arclen NaN-padding contract in
    # types.py). Degenerate envs (m < 3) NaN-fill the whole row and zero length.
    e = wp.tid()
    base = e * n_max
    m = count[e]
    if m > n_max:
        m = n_max
    if m < 3:
        length[e] = 0.0
        for i in range(n_max):
            tangent[base + i] = wp.vec3f(wp.nan, wp.nan, wp.nan)
            arclen[base + i] = wp.nan
        return
    acc = float(0.0)
    for i in range(n_max):
        if i < m:
            if i > 0:
                acc = acc + wp.length(center[base + i] - center[base + i - 1])
            arclen[base + i] = acc
            prev = ((i - 1) % m + m) % m
            nxt = (i + 1) % m
            d = center[base + nxt] - center[base + prev]
            l = wp.length(d)
            if l > 1.0e-12:
                tangent[base + i] = d / l
            else:
                tangent[base + i] = wp.vec3f(0.0, 0.0, 0.0)
        else:
            tangent[base + i] = wp.vec3f(wp.nan, wp.nan, wp.nan)
            arclen[base + i] = wp.nan
    length[e] = acc + wp.length(center[base] - center[base + m - 1])

