"""Batched box-vs-track out-of-bounds queries (segments backend + facade).

``CollisionChecker`` binds to a :class:`~track_gen.results.Track` batch and answers, per
oriented box, whether the box has left the drivable band (inside the outer loop AND
outside the inner loop), with full contact info. The default ``segments``
backend is exact: one Warp thread per box scans the env's boundary segments.
The ``sdf`` backend (``collision_sdf.py``) trades exactness near boundaries
for cheap queries against baked per-env signed-distance grids: the minimum of
the interpolated field over the box outline and centre.

Layout follows the package conventions: flat ``[E * max_boxes]`` wp.arrays,
NaN for inactive slots, in-place reuse of the output ``BoxContact`` across
``query()`` calls (use ``clone()`` for snapshots), and no host syncs, so
``query()``/``bake()`` are CUDA-graph capturable as-is.

Invalid envs: when the source has ``valid``, an env with ``valid[e] ==
0`` reads like a poisoned (degenerate) one with both backends: every active box gets
``oob = 1``, NaN ``distance`` / ``nearest`` / ``normal`` and ``boundary = -1`` (the SDF
bake writes NaN phi, ``bid = -1`` and the box ``(-1, -1)-(1, 1)``); inactive slots (NaN
position) keep ``oob = 0``.

``DiscChecker`` answers the same oriented-box query against disc obstacles (gate posts,
physical cones, point props). ``GateSDFChecker`` tests a sphere agent against the
material of 3D gates whose shape is an analytic signed-distance field
(:class:`GateShape`: the built-in :class:`SquareFrame` and :class:`RoundFrame`, or a
subclass with its own ``@wp.func`` ``sdf``), over a window of gates around the current
target; its :class:`GateContact` carries the hit flag, penetration depth, signed
clearance, push-out normal and nearest gate.
"""
from __future__ import annotations

from dataclasses import dataclass

import warp as wp

from ._kernels.collision_geom import (
    _box_corner,
    _closest_on_seg,
    _crossing,
    _is_nan3,
    _pick4,
    _point_to_local_box_dist,
    _quat_yaw,
    _rot2,
    _safe_normalize2,
    _seg_hits_aabb,
)
from .exec.context import LaunchContext, _call_context, _note_rebind, _probe_recorded
from ._types.runtime import _BIG, _init
from .ops.check import check_array as _check_arr
from .results import HasBand, _check_and_bind


@dataclass
class BoxContact:
    """Batched box-vs-track contact result, flat ``[E * max_boxes]`` per field.

    .. warning::

        ``CollisionChecker.query()`` returns the SAME ``BoxContact`` instance on
        every call and overwrites its buffers in place. Call ``clone()`` for a
        fully-owned snapshot.

    Attributes
    ----------
    oob : wp.array
        ``int32`` — 1 if the box crosses a boundary or lies outside the band.
    distance : wp.array
        ``float32`` signed clearance: positive = margin from the box to the
        nearest boundary; negative = deepest corner penetration when OOB
        (0.0 when the box only edge-crosses a boundary with all corners
        inside). With ``method="sdf"`` it is the minimum of the interpolated
        signed-distance field over the box outline and centre, so an edge
        crossing a side reads negative too (``oob == (distance < 0)``).
        NaN for inactive slots. Cf. :class:`DiscContact.depth
        <track_gen.collision.DiscContact>`, which reports an UNSIGNED
        penetration depth (0.0 = no hit) rather than a signed clearance.
    nearest : wp.array
        ``vec2f`` nearest point on the boundary polylines to the box.
    normal : wp.array
        ``vec2f`` boundary normal at ``nearest``, pointing INTO the band.
    boundary : wp.array
        ``int32`` — 0 = inner boundary, 1 = outer boundary, -1 = inactive slot,
        degenerate track (count < 3) or invalid env (``valid[e] == 0``); with
        ``method="sdf"`` also -1 for a box whose corners are not finite (NaN or inf
        half-extents, yaw or position; reported ``oob=1`` with NaN geometry).
    """

    oob: wp.array
    distance: wp.array
    nearest: wp.array
    normal: wp.array
    boundary: wp.array

    def clone(self) -> "BoxContact":
        """Return a deep copy whose Warp buffers do not alias this result."""
        return BoxContact(
            oob=wp.clone(self.oob),
            distance=wp.clone(self.distance),
            nearest=wp.clone(self.nearest),
            normal=wp.clone(self.normal),
            boundary=wp.clone(self.boundary),
        )


@wp.kernel
def _box_query_segments_k(
    inner: wp.array(dtype=wp.vec3f),
    outer: wp.array(dtype=wp.vec3f),
    center: wp.array(dtype=wp.vec3f),
    count: wp.array(dtype=wp.int32),
    valid: wp.array(dtype=wp.int32),
    has_valid: int,
    n_max: int,
    max_boxes: int,
    position: wp.array(dtype=wp.vec3f),
    orientation: wp.array(dtype=wp.quatf),
    half_extents: wp.array(dtype=wp.vec2f),
    out_oob: wp.array(dtype=wp.int32),
    out_distance: wp.array(dtype=wp.float32),
    out_nearest: wp.array(dtype=wp.vec2f),
    out_normal: wp.array(dtype=wp.vec2f),
    out_boundary: wp.array(dtype=wp.int32),
):
    t = wp.tid()
    e = t // max_boxes
    nan2 = wp.vec2f(wp.nan, wp.nan)

    pos3 = position[t]
    if _is_nan3(pos3) == 1:
        out_oob[t] = 0
        out_distance[t] = wp.nan
        out_nearest[t] = nan2
        out_normal[t] = nan2
        out_boundary[t] = -1
        return
    # Planar OOB semantics: project the box pose to xy.
    pos = wp.vec2f(pos3[0], pos3[1])

    m = count[e]
    if m > n_max:
        m = n_max
    if has_valid != 0:
        if valid[e] == 0:
            m = 0   # an invalid env reads like a poisoned one
    if m < 3:
        # Degenerate/invalid track: conservative OOB, NaN geometry.
        out_oob[t] = 1
        out_distance[t] = wp.nan
        out_nearest[t] = nan2
        out_normal[t] = nan2
        out_boundary[t] = -1
        return

    yw = _quat_yaw(orientation[t])
    he = half_extents[t]
    ux = _rot2(yw, wp.vec2f(1.0, 0.0))
    uy = _rot2(yw, wp.vec2f(0.0, 1.0))
    c0 = _box_corner(pos, ux, uy, he, 0)
    c1 = _box_corner(pos, ux, uy, he, 1)
    c2 = _box_corner(pos, ux, uy, he, 2)
    c3 = _box_corner(pos, ux, uy, he, 3)

    base = e * n_max

    # Per-corner crossing counts and min distances to each boundary polyline.
    cn_in = wp.vec4f(0.0, 0.0, 0.0, 0.0)
    cn_out = wp.vec4f(0.0, 0.0, 0.0, 0.0)
    dc_in = wp.vec4f(_BIG, _BIG, _BIG, _BIG)
    dc_out = wp.vec4f(_BIG, _BIG, _BIG, _BIG)

    crossed = int(0)
    best_d = _BIG
    best_pt = wp.vec2f(0.0, 0.0)
    best_bnd = int(0)
    best_i = int(0)

    for j in range(2 * m):
        bnd = int(0)
        i = j
        if j >= m:
            bnd = int(1)
            i = j - m
        i2 = i + 1
        if i2 == m:
            i2 = 0
        a = wp.vec2f(0.0, 0.0)
        b = wp.vec2f(0.0, 0.0)
        if bnd == 0:
            a3 = inner[base + i]
            b3 = inner[base + i2]
            a = wp.vec2f(a3[0], a3[1])
            b = wp.vec2f(b3[0], b3[1])
        else:
            a3 = outer[base + i]
            b3 = outer[base + i2]
            a = wp.vec2f(a3[0], a3[1])
            b = wp.vec2f(b3[0], b3[1])

        # Box<->segment distance candidates: box corners vs the segment ...
        cand_d = _BIG
        cand_pt = a
        for k in range(4):
            ck = _pick4(c0, c1, c2, c3, k)
            cr = float(_crossing(ck, a, b))
            cp = _closest_on_seg(ck, a, b)
            dk = wp.length(ck - cp)
            if bnd == 0:
                cn_in[k] = cn_in[k] + cr
                dc_in[k] = wp.min(dc_in[k], dk)
            else:
                cn_out[k] = cn_out[k] + cr
                dc_out[k] = wp.min(dc_out[k], dk)
            if dk < cand_d:
                cand_d = dk
                cand_pt = cp

        # ... plus the segment start vertex vs the solid box (the end vertex is
        # the next segment's start, so the closed loop covers every vertex).
        al = _rot2(-yw, a - pos)
        bl = _rot2(-yw, b - pos)
        d_end = _point_to_local_box_dist(al, he)
        if d_end < cand_d:
            cand_d = d_end
            cand_pt = a
        if _seg_hits_aabb(al, bl, he) == 1:
            crossed = int(1)
            cand_d = 0.0
            cand_pt = _closest_on_seg(pos, a, b)

        if cand_d < best_d:
            best_d = cand_d
            best_pt = cand_pt
            best_bnd = bnd
            best_i = i

    inside = int(1)
    worst_pen = 0.0
    for k in range(4):
        pen_k = 0.0
        if int(cn_in[k]) % 2 == 1:   # corner inside the inner hole
            inside = int(0)
            pen_k = dc_in[k]
        if int(cn_out[k]) % 2 == 0:  # corner outside the outer loop
            inside = int(0)
            pen_k = wp.max(pen_k, dc_out[k])
        worst_pen = wp.max(worst_pen, pen_k)

    oob = int(0)
    if inside == 0 or crossed == 1:
        oob = int(1)

    dist = best_d
    if oob == 1:
        dist = -worst_pen

    # Normal of the argmin segment, oriented into the band via the
    # index-aligned centerline point.
    i2 = best_i + 1
    if i2 == m:
        i2 = 0
    sa = wp.vec2f(0.0, 0.0)
    sb = wp.vec2f(0.0, 0.0)
    if best_bnd == 0:
        sa3 = inner[base + best_i]
        sb3 = inner[base + i2]
        sa = wp.vec2f(sa3[0], sa3[1])
        sb = wp.vec2f(sb3[0], sb3[1])
    else:
        sa3 = outer[base + best_i]
        sb3 = outer[base + i2]
        sa = wp.vec2f(sa3[0], sa3[1])
        sb = wp.vec2f(sb3[0], sb3[1])
    seg = sb - sa
    nrm = wp.vec2f(-seg[1], seg[0])
    cpt3 = center[base + best_i]
    cpt = wp.vec2f(cpt3[0], cpt3[1])
    if wp.length(nrm) < 1.0e-8:
        nrm = cpt - best_pt
    nrm = _safe_normalize2(nrm)
    if wp.dot(cpt - best_pt, nrm) < 0.0:
        nrm = -nrm

    out_oob[t] = oob
    out_distance[t] = dist
    out_nearest[t] = best_pt
    out_normal[t] = nrm
    out_boundary[t] = best_bnd


class CollisionChecker:
    """Batched box-vs-track out-of-bounds checker bound to a
    :class:`~track_gen.results.Track`.

    Because ``TrackGenerator.generate()`` overwrites its ``Track`` buffers in
    place, the ``segments`` backend always reads the CURRENT track batch with
    no rebind step. The ``sdf`` backend requires ``bake()`` after each
    ``generate()`` call.

    ``query()`` is allocation-free and host-sync-free (CUDA-graph
    capturable); its launches are stream-ordered, so a consumer on another
    stream must order itself explicitly. ``query()`` returns the same
    preallocated :class:`BoxContact` on every call (:attr:`result`).

    The source's ``valid`` is read when present (checked at construction like the
    required members): an invalid env reads as out of bounds with NaN
    geometry (see the module docstring).
    """

    #: The topologies this component supports (closed loops only in 0.x).
    topology = "closed"

    def __init__(self, track: HasBand, max_boxes: int, method: str = "segments",
                 sdf_resolution: int = 128, sdf_padding: "float | None" = None,
                 position: "wp.array | None" = None,
                 orientation: "wp.array | None" = None,
                 half_extents: "wp.array | None" = None) -> None:
        """Bind to a :class:`~track_gen.results.Track` batch and allocate the result
        buffers.

        Args:
            track: the bound track batch; the ``segments`` backend reads its
                buffers directly on every ``query()`` (no rebind needed after
                ``generate()``).
            max_boxes: query stride (boxes per env); must be >= 1.
            method: ``"segments"`` (exact, default) or ``"sdf"`` (baked,
                approximate near boundaries; see the module docstring).
            sdf_resolution: ``method="sdf"`` only — grid side length in
                texels per env (>= 8; default 128). Ignored for ``"segments"``.
            sdf_padding: ``method="sdf"`` only — per-side AABB padding in
                world units the grid is expanded by. ``None`` (default)
                selects AUTO padding: 10% of the larger AABB extent
                (``max(width, height)``) of each env's track, computed at
                bake time. Pass a positive float to override with a fixed
                padding for every env.
            position, orientation, half_extents: optional constructor binding
                (all-or-none); equivalent to calling :meth:`bind_inputs`
                right after construction.
        """
        _init()
        if int(max_boxes) < 1:
            raise ValueError(f"max_boxes must be >= 1, got {max_boxes!r}")
        if method not in ("segments", "sdf"):
            raise ValueError(
                f"method must be one of {{'segments', 'sdf'}}, got {method!r}")
        if int(sdf_resolution) < 8:
            raise ValueError(
                f"sdf_resolution must be >= 8, got {sdf_resolution!r}")
        if sdf_padding is not None and float(sdf_padding) <= 0.0:
            raise ValueError(
                f"sdf_padding must be > 0 (or None for auto), got {sdf_padding!r}")
        # The members checked here are the ones bound (read once: stable pointers).
        lay, self._track = _check_and_bind(track, HasBand, consumer="CollisionChecker",
                                           members=("center", "outer", "inner", "count"),
                                           optional=("valid",), topology=self.topology)
        E = int(lay.num_envs)
        self._method = method
        self._recorded = False
        self._E = E
        self._n_max = int(lay.stride)
        self._B = int(max_boxes)
        self._device = lay.device

        n = E * self._B
        dev = self._device
        self._contact = BoxContact(
            oob=wp.zeros(n, dtype=wp.int32, device=dev),
            distance=wp.zeros(n, dtype=wp.float32, device=dev),
            nearest=wp.zeros(n, dtype=wp.vec2f, device=dev),
            normal=wp.zeros(n, dtype=wp.vec2f, device=dev),
            boundary=wp.zeros(n, dtype=wp.int32, device=dev),
        )
        self._bound: "tuple | None" = None
        if position is not None or orientation is not None \
                or half_extents is not None:
            if position is None or orientation is None or half_extents is None:
                raise ValueError(
                    "bind all of position/orientation/half_extents or none")
            self.bind_inputs(position, orientation, half_extents)
        if method == "sdf":
            R = int(sdf_resolution)
            self._sdf_resolution = R
            self._sdf_padding = -1.0 if sdf_padding is None else float(sdf_padding)
            self._sdf_lo = wp.zeros(E, dtype=wp.vec2f, device=dev)
            self._sdf_hi = wp.zeros(E, dtype=wp.vec2f, device=dev)
            self._sdf_phi = wp.zeros(E * R * R, dtype=wp.float32, device=dev)
            self._sdf_bid = wp.zeros(E * R * R, dtype=wp.int8, device=dev)
            self.bake()

    @property
    def method(self) -> str:
        """The backend, ``"segments"`` or ``"sdf"`` (read-only)."""
        return self._method

    @property
    def result(self) -> BoxContact:
        """The preallocated :class:`BoxContact` :meth:`query` writes and returns (the
        same instance for the checker's lifetime)."""
        return self._contact

    def _valid_args(self) -> tuple:
        t = self._track
        return (t.count, 0) if t.valid is None else (t.valid, 1)

    def bake(self, stream=None, *, ctx=None) -> None:
        """(Re)bake the per-env SDF grids from the bound Track.

        Required after every ``TrackGenerator.generate()`` call when
        ``method="sdf"`` (the segments backend needs no rebake). Pure kernel
        launches — CUDA-graph capturable.

        Args:
            stream: optional wp.Stream (or 'torch') to run on; by default the
                stream is resolved per track_gen.exec (an enclosing
                torch.cuda.graph capture is adopted, else Warp's current
                stream).
            ctx: optional :class:`~track_gen.exec.LaunchContext` on the checker's
                device to emit on (exclusive with ``stream=``: ``TypeError``).

        Raises:
            ValueError: if this checker was constructed with ``method="segments"``.
        """
        if self._method != "sdf":
            raise ValueError("bake() is only valid for method='sdf' checkers")
        ctx = _call_context(self._device, stream, ctx)
        from ._kernels import collision_sdf
        t = self._track
        E = self._E
        R = self._sdf_resolution
        valid, has_valid = self._valid_args()
        ctx.launch(collision_sdf._track_aabb_k, E,
                   [t.outer, t.count, valid, has_valid, self._n_max,
                    self._sdf_padding, 0.1, self._sdf_lo, self._sdf_hi])
        ctx.launch(collision_sdf._sdf_bake_k, E * R * R,
                   [t.inner, t.outer, t.count, valid, has_valid, self._n_max, R,
                    self._sdf_lo, self._sdf_hi, self._sdf_phi, self._sdf_bid])
        ctx.sync()

    def _validate_inputs(self, position, orientation, half_extents) -> None:
        n = (self._E * self._B,)
        _check_arr("position", position, n, wp.vec3f, self._device)
        _check_arr("orientation", orientation, n, wp.quatf, self._device)
        _check_arr("half_extents", half_extents, n, wp.vec2f, self._device)

    def bind_inputs(self, position: wp.array, orientation: wp.array,
                    half_extents: wp.array) -> None:
        """Bind stable per-step input buffers (validated once, here).

        After binding, ``query()`` takes no arguments and reads these arrays
        in place each call — the natural CUDA-graph pattern: the sim writes
        poses into its stable buffers and replays the captured query. The
        arrays must keep the same ``.ptr`` for the binding's lifetime: replacing
        one after ``query()`` was recorded into a capture warns
        (:class:`~track_gen.exec.RebindAfterCaptureWarning`).
        """
        self._validate_inputs(position, orientation, half_extents)
        new = (position, orientation, half_extents)
        _note_rebind(self, self._bound, new, "query", stacklevel=2)
        self._bound = new

    def query(self, position: "wp.array | None" = None,
              orientation: "wp.array | None" = None,
              half_extents: "wp.array | None" = None,
              stream=None, *, ctx=None) -> BoxContact:
        """Compute contact info for ``E * max_boxes`` oriented boxes.

        Two modes:

        - Bound mode: after ``bind_inputs()``, call ``query()`` with no
          arguments; it reads the bound arrays in place each call (the
          arrays must keep the same ``.ptr`` for the binding's lifetime —
          write new poses into them rather than rebinding, e.g. under
          CUDA-graph capture).
        - Per-call mode: if not bound, pass ``position``, ``orientation`` and
          ``half_extents`` explicitly on every call.

        Args:
            position: ``[E*max_boxes]`` ``vec3f`` box centers (the query
                projects to xy; OOB semantics stay planar). NaN marks an
                inactive slot (NaN outputs, ``oob=0``, ``boundary=-1``).
                Required in per-call mode; omit in bound mode.
            orientation: ``[E*max_boxes]`` ``quatf`` box orientations
                (``wp.quatf(x, y, z, w)``; the query uses the yaw about +z).
                Required in per-call mode; omit in bound mode.
            half_extents: ``[E*max_boxes]`` ``vec2f`` per-box half sizes
                (planar boxes). Required in per-call mode; omit in bound mode.
            stream: optional wp.Stream (or 'torch') to run on; by default the
                stream is resolved per track_gen.exec (an enclosing
                torch.cuda.graph capture is adopted, else Warp's current
                stream).
            ctx: optional :class:`~track_gen.exec.LaunchContext` on the checker's
                device to emit on (exclusive with ``stream=``: ``TypeError``).

        Returns:
            The checker's preallocated :class:`BoxContact` (same instance every
            call; buffers overwritten in place).

        Raises:
            ValueError: on shape/dtype/device mismatch, or on mode misuse
                (passing arguments while bound, or omitting them while not
                bound).
        """
        if self._bound is not None:
            if position is not None or orientation is not None \
                    or half_extents is not None:
                raise ValueError(
                    "checker inputs are bound; call query() with no arguments")
            position, orientation, half_extents = self._bound
        else:
            if position is None or orientation is None or half_extents is None:
                raise ValueError(
                    "checker is not bound; pass position, orientation and "
                    "half_extents to query() or call bind_inputs() first")
            self._validate_inputs(position, orientation, half_extents)
        ctx = _call_context(self._device, stream, ctx)
        _probe_recorded(self, ctx)
        n = self._E * self._B
        t = self._track
        c = self._contact
        if self._method == "segments":
            valid, has_valid = self._valid_args()
            ctx.launch(
                _box_query_segments_k, n,
                [t.inner, t.outer, t.center, t.count, valid, has_valid,
                 self._n_max, self._B,
                 position, orientation, half_extents,
                 c.oob, c.distance, c.nearest, c.normal, c.boundary],
            )
        else:
            from ._kernels import collision_sdf
            ctx.launch(
                collision_sdf._box_query_sdf_k, n,
                [self._sdf_lo, self._sdf_hi, self._sdf_phi, self._sdf_bid,
                 self._sdf_resolution, self._B,
                 position, orientation, half_extents,
                 c.oob, c.distance, c.nearest, c.normal, c.boundary],
            )
        ctx.sync()
        return c

from ._kernels.collision_discs import DiscChecker, DiscContact  # noqa: E402
from ._kernels.collision_gate_sdf import GateContact, GateSDFChecker  # noqa: E402
from ._kernels.gate_shapes import GateShape, RoundFrame, SquareFrame  # noqa: E402

__all__ = ["BoxContact", "CollisionChecker", "DiscChecker", "DiscContact", "GateContact",
           "GateSDFChecker", "GateShape", "RoundFrame", "SquareFrame"]
