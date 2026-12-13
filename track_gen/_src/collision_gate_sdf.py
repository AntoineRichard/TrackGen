"""Sphere-vs-gate collision against an analytic gate shape (:class:`GateShape`).

The agent is a sphere of ``radius``. For each gate inside a fixed index window around
the CURRENT target checkpoint (prev, target, and the next ``window - 2`` gates; NaN or
invalid gates skipped) the agent position is moved into the gate's local frame
(x=forward/depth, y=left, z=up) and ``d = shape.sdf(local, hs, prm) - radius`` is
evaluated; the result is the minimum over the window (:class:`GateContact`). Fixed-size,
so the query is one kernel, allocation-free and capture-safe.

The kernel is built per ``sdf`` function (Warp dynamic kernel creation, each in its own
``module="unique"`` module), cached in a module-level dict and loaded at checker
construction, so :meth:`GateSDFChecker.query` never compiles inside a capture.
"""
from __future__ import annotations

from dataclasses import dataclass

import warp as wp

from .collision_geom import _is_nan3
from .gate_shapes import GateShape
from ..exec.context import _call_context, _note_rebind, _probe_recorded
from .runtime import _BIG, _check_arr, _init
from ..results import HasGateFrames, _check_and_bind

__all__ = ["GateContact", "GateSDFChecker"]


@dataclass
class GateContact:
    """Per-env gate-collision result; overwritten in place per query.

    hit : [E] int32 — 1 iff the sphere penetrates the material of a gate in the window
        (``distance < 0``).
    depth : [E] float32 — penetration depth ``max(0, -distance)``.
    distance : [E] float32 — the minimum signed sphere-surface clearance over the window
        (``sdf - radius``; positive = clear); ``_BIG`` (1e30) when no gate is checkable.
    normal : [E] vec3f — world-frame unit SDF gradient at the nearest gate (pointing
        away from the material: the push-out direction); zero when no gate is checkable
        or the gradient vanishes.
    gate : [E] int32 — index of the nearest gate within its env, or -1.
    """

    hit: wp.array
    depth: wp.array
    distance: wp.array
    normal: wp.array
    gate: wp.array

    def clone(self) -> "GateContact":
        return GateContact(hit=wp.clone(self.hit), depth=wp.clone(self.depth),
                           distance=wp.clone(self.distance),
                           normal=wp.clone(self.normal), gate=wp.clone(self.gate))


_KERNELS: dict = {}


def _gate_sdf_kernel(sdf: wp.Function) -> wp.Kernel:
    """The query kernel for the gate-shape ``sdf`` (built once per function object)."""
    cached = _KERNELS.get(sdf)
    if cached is not None:
        return cached

    @wp.kernel(module="unique")
    def _gate_sdf_query_k(
        gate_pos: wp.array(dtype=wp.vec3f),
        gate_quat: wp.array(dtype=wp.quatf),
        gate_hs: wp.array(dtype=wp.float32),
        gate_count: wp.array(dtype=wp.int32),
        gate_valid: wp.array(dtype=wp.int32),
        max_gates: int,
        next_cp: wp.array(dtype=wp.int32),
        window: int,
        position: wp.array(dtype=wp.vec3f),
        radius: float,
        prm: wp.vec4f,
        out_hit: wp.array(dtype=wp.int32),
        out_depth: wp.array(dtype=wp.float32),
        out_distance: wp.array(dtype=wp.float32),
        out_normal: wp.array(dtype=wp.vec3f),
        out_gate: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        out_hit[e] = 0
        out_depth[e] = 0.0
        out_distance[e] = _BIG
        out_normal[e] = wp.vec3f(0.0, 0.0, 0.0)
        out_gate[e] = -1
        n = gate_count[e]
        if n > max_gates:
            n = max_gates
        if gate_valid[e] == 0 or n < 1:
            return
        base = e * max_gates
        p = position[e]
        if _is_nan3(p) == 1:
            return
        g0 = next_cp[e] - 1
        best = float(_BIG)
        best_gi = int(-1)
        best_lp = wp.vec3f(0.0, 0.0, 0.0)
        best_q = wp.quatf(0.0, 0.0, 0.0, 1.0)
        best_hs = float(0.0)
        for k in range(window):
            gi = ((g0 + k) % n + n) % n
            c = gate_pos[base + gi]
            q = gate_quat[base + gi]
            hs = gate_hs[base + gi]
            if c[0] != c[0] or hs != hs:
                continue
            lp = wp.quat_rotate_inv(q, p - c)
            d = sdf(lp, hs, prm) - radius
            if d < best:
                best = d
                best_gi = gi
                best_lp = lp
                best_q = q
                best_hs = hs
        if best_gi < 0:
            return
        # Central differences of the SDF at the nearest gate, in its local frame.
        h = 1.0e-3 * (best_hs + 1.0e-3)
        dx = wp.vec3f(h, 0.0, 0.0)
        dy = wp.vec3f(0.0, h, 0.0)
        dz = wp.vec3f(0.0, 0.0, h)
        g = wp.vec3f(sdf(best_lp + dx, best_hs, prm) - sdf(best_lp - dx, best_hs, prm),
                     sdf(best_lp + dy, best_hs, prm) - sdf(best_lp - dy, best_hs, prm),
                     sdf(best_lp + dz, best_hs, prm) - sdf(best_lp - dz, best_hs, prm))
        ln = wp.length(g)
        nrm = wp.vec3f(0.0, 0.0, 0.0)
        if ln > 1.0e-12:
            nrm = wp.quat_rotate(best_q, g / ln)
        if best < 0.0:
            out_hit[e] = 1
            out_depth[e] = -best
        out_distance[e] = best
        out_normal[e] = nrm
        out_gate[e] = best_gi

    _KERNELS[sdf] = _gate_sdf_query_k
    return _gate_sdf_query_k


class GateSDFChecker:
    """See module docstring. Mirrors DiscChecker's bind/query lifecycle.

    ``seq`` is any :class:`~track_gen.results.HasGateFrames` (it reads ``position``,
    ``orientation``, ``half_size``, ``count`` and ``valid``), checked at construction;
    ``num_envs`` must equal its ``num_envs``. ``shape`` is a :class:`GateShape`
    (validated, and its parameters packed, at construction); ``radius`` is the agent's
    sphere radius."""

    #: The topologies this component supports (closed loops only in 0.x).
    topology = "closed"

    def __init__(self, seq: HasGateFrames, num_envs: int, shape: GateShape,
                 radius: float, window: int = 4) -> None:
        _init()
        if not (float(radius) > 0.0):
            raise ValueError(f"GateSDFChecker: radius must be > 0, got {radius!r}")
        if int(window) < 1:
            raise ValueError(f"GateSDFChecker: window must be >= 1, got {window!r}")
        if not isinstance(shape, GateShape):
            raise TypeError(f"GateSDFChecker: shape must be a GateShape, got "
                            f"{type(shape).__name__}")
        if not isinstance(getattr(type(shape), "sdf", None), wp.Function):
            raise TypeError(f"GateSDFChecker: {type(shape).__name__}.sdf must be a "
                            f"@wp.func, got {type(getattr(shape, 'sdf', None)).__name__}")
        try:
            shape.validate()
            prm = shape.packed()
        except ValueError as exc:
            raise ValueError(f"GateSDFChecker: invalid {type(shape).__name__}: {exc}"
                             ) from exc
        E = int(num_envs)
        # The members checked here are the ones bound (read once: stable pointers).
        lay, bound = _check_and_bind(seq, HasGateFrames, consumer="GateSDFChecker",
                                     members=("position", "orientation", "half_size",
                                              "count", "valid"), topology=self.topology)
        if E != int(lay.num_envs):
            raise ValueError(f"GateSDFChecker: num_envs={num_envs!r}, but the gates hold "
                             f"{lay.num_envs} envs")
        self._seq = bound
        self._E = E
        self._G = int(lay.stride)
        self._shape = shape
        self._prm = prm
        self._radius = float(radius)
        self._window = int(window)
        self._device = lay.device
        self._kernel = _gate_sdf_kernel(type(shape).sdf)
        wp.load_module(self._kernel.module, device=self._device)
        self._pos: "wp.array | None" = None
        self._next: "wp.array | None" = None
        self._recorded = False
        dev = self._device
        self._contact = GateContact(
            hit=wp.zeros(E, dtype=wp.int32, device=dev),
            depth=wp.zeros(E, dtype=wp.float32, device=dev),
            distance=wp.full(E, _BIG, dtype=wp.float32, device=dev),
            normal=wp.zeros(E, dtype=wp.vec3f, device=dev),
            gate=wp.full(E, -1, dtype=wp.int32, device=dev))

    @property
    def shape(self) -> GateShape:
        """The :class:`GateShape` this checker tests against."""
        return self._shape

    @property
    def result(self) -> GateContact:
        """The preallocated :class:`GateContact` :meth:`query` writes and returns (the
        same instance for the checker's lifetime)."""
        return self._contact

    def bind_inputs(self, position: wp.array) -> None:
        """Bind the stable ``[E]`` vec3f agent-position buffer (replacing it after
        ``query()`` was recorded into a capture warns:
        :class:`~track_gen.exec.RebindAfterCaptureWarning`)."""
        _check_arr("position", position, (self._E,), wp.vec3f, self._device)
        old = None if self._pos is None else (self._pos,)
        _note_rebind(self, old, (position,), "query", stacklevel=2)
        self._pos = position

    def bind_window(self, next_cp: wp.array) -> None:
        """Bind the [E] int32 current-target buffer (ProgressTracker state, e.g.
        ``ProgressTracker.result.next_checkpoint``)."""
        _check_arr("next_cp", next_cp, (self._E,), wp.int32, self._device)
        old = None if self._next is None else (self._next,)
        _note_rebind(self, old, (next_cp,), "query", stacklevel=2)
        self._next = next_cp

    def query(self, stream=None, *, ctx=None) -> GateContact:
        """Sphere-vs-gate-shape contact on the bound inputs and window.

        Args:
            stream: optional wp.Stream (or 'torch') to run on; by default the
                stream is resolved per track_gen.exec (an enclosing
                torch.cuda.graph capture is adopted, else Warp's current
                stream).
            ctx: optional :class:`~track_gen.exec.LaunchContext` on the checker's
                device to emit on (exclusive with ``stream=``: ``TypeError``).
        """
        if self._pos is None or self._next is None:
            raise RuntimeError("call bind_inputs() and bind_window() first")
        ctx = _call_context(self._device, stream, ctx)
        _probe_recorded(self, ctx)
        s = self._seq
        c = self._contact
        ctx.launch(self._kernel, self._E,
                   [s.position, s.orientation, s.half_size, s.count,
                    s.valid, self._G, self._next, self._window,
                    self._pos, self._radius, self._prm,
                    c.hit, c.depth, c.distance, c.normal, c.gate])
        ctx.sync()
        return c
