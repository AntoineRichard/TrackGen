"""Deliberately broken generator plugins: each breaks ONE rule of the generator contract.

``tests/test_conformance.py`` registers them (``register_broken``) and asserts that
``track_gen.testing.check_generator`` rejects each with exactly the check it breaks:

=========================  ====================================  ========================
name                       defect                                failing check
=========================  ====================================  ========================
``broken.host_sync``       reads the seeds back (``.numpy()``)   ``hot_path.host_sync``
``broken.alloc``           allocates a staging buffer per call   ``hot_path.allocation``
``broken.nan``             writes NaN into valid envs            ``output.finite``
``broken.topology``        launch dims follow a call counter     ``hot_path.topology``
``broken.batch``           env e reads env e+1's seed            ``batch_independence``
``broken.implicit_stream``   ``wp.launch`` without ``stream=``     ``hot_path.stream``
``broken.stateful``        a device counter changes every call   ``statelessness``
``broken.constant``        ignores the seeds                     ``diversity``
``broken.open``            writes half a circle                  ``output.closed``
``broken.global_buffer``   stages through a module-level buffer  ``hot_path.buffers``
``broken.shared_scratch``  its scratch holds a buffer shared by  ``hot_path.buffers``
                           every instance
``broken.unwritten``       some envs never write their last      ``output.finite``
                           point
``broken.no_valid``        never writes ``out_valid``            ``output.shape``
``broken.tiled``           ``wp.launch_tiled`` without           ``hot_path.stream``
                           ``stream=``
``broken.assign``          ``xy.assign(staging)``                ``hot_path.stream``
=========================  ====================================  ========================

The first five are the ones the conformance spec names (:data:`FIVE`). Apart from its
defect each one is :mod:`tests._plugin_toys`' ``toy.circle`` (a jittered circle of
``b.raw`` points per env, keyed by the env's seed), so every other check passes.

:data:`EDGE` holds toys that look unusual but honour the contract, so every check must
pass: ``edge.stadium`` (a loop closed by one of its two long straights),
``edge.rejecting`` (rejects the odd-seeded envs by writing NaN and ``out_valid = 0``)
and ``edge.struct_scratch`` (its scratch is a per-instance ``wp.struct``, launched as a
struct argument).
"""
from __future__ import annotations

import itertools

import warp as wp

from track_gen.plugin import Stage

_RADIUS = 0.6      # in units of b.scale, as toy.circle


@wp.func
def _circle_point(seed: wp.int32, i: int, n: int, radius: float):
    state = wp.rand_init(seed)
    r = radius * (0.9 + 0.2 * wp.randf(state))
    t = 2.0 * wp.pi * float(i) / float(n)
    return wp.vec2f(r * wp.cos(t), r * wp.sin(t))


@wp.kernel
def _circle_k(seeds: wp.array(dtype=wp.int32), n: int, radius: float,
              out: wp.array(dtype=wp.vec2f), valid: wp.array(dtype=wp.int32)):
    e, i = wp.tid()
    out[e * n + i] = _circle_point(seeds[e], i, n, radius)
    if i == 0:
        valid[e] = 1


@wp.kernel
def _circle_flat_k(seeds: wp.array(dtype=wp.int32), n: int, total: int, radius: float,
                   out: wp.array(dtype=wp.vec2f), valid: wp.array(dtype=wp.int32)):
    t = wp.tid()
    if t >= total:          # tolerates a launch larger than the batch
        return
    e = t // n
    i = t - e * n
    out[t] = _circle_point(seeds[e], i, n, radius)
    if i == 0:
        valid[e] = 1


@wp.kernel
def _circle_nan_k(seeds: wp.array(dtype=wp.int32), n: int, radius: float,
                  out: wp.array(dtype=wp.vec2f), valid: wp.array(dtype=wp.int32)):
    e, i = wp.tid()
    p = _circle_point(seeds[e], i, n, radius)
    if seeds[e] % 4 == 3 and i == n // 2:
        p = wp.vec2f(wp.nan, wp.nan)          # the defect: NaN in an env marked valid
    out[e * n + i] = p
    if i == 0:
        valid[e] = 1


@wp.kernel
def _circle_neighbour_k(seeds: wp.array(dtype=wp.int32), n: int, num_envs: int,
                        radius: float, out: wp.array(dtype=wp.vec2f),
                        valid: wp.array(dtype=wp.int32)):
    e, i = wp.tid()
    # the defect: the radius jitter is drawn from the NEXT env's seed
    out[e * n + i] = _circle_point(seeds[(e + 1) % num_envs], i, n, radius)
    if i == 0:
        valid[e] = 1


@wp.kernel
def _circle_offset_k(seeds: wp.array(dtype=wp.int32), offset: wp.array(dtype=wp.int32),
                     n: int, radius: float, out: wp.array(dtype=wp.vec2f),
                     valid: wp.array(dtype=wp.int32)):
    e, i = wp.tid()
    # the defect: the draw also depends on a counter the generator keeps on device
    out[e * n + i] = _circle_point(seeds[e] + offset[0], i, n, radius)
    if i == 0:
        valid[e] = 1


@wp.kernel
def _bump_k(counter: wp.array(dtype=wp.int32)):
    counter[0] = counter[0] + 1


@wp.kernel
def _circle_constant_k(n: int, radius: float, out: wp.array(dtype=wp.vec2f),
                       valid: wp.array(dtype=wp.int32)):
    e, i = wp.tid()
    t = 2.0 * wp.pi * float(i) / float(n)        # the defect: no seed at all
    out[e * n + i] = wp.vec2f(radius * wp.cos(t), radius * wp.sin(t))
    if i == 0:
        valid[e] = 1


@wp.kernel
def _half_circle_k(seeds: wp.array(dtype=wp.int32), n: int, radius: float,
                   out: wp.array(dtype=wp.vec2f), valid: wp.array(dtype=wp.int32)):
    e, i = wp.tid()
    state = wp.rand_init(seeds[e])
    r = radius * (0.9 + 0.2 * wp.randf(state))
    t = wp.pi * float(i) / float(n - 1)          # the defect: only half a turn
    out[e * n + i] = wp.vec2f(r * wp.cos(t), r * wp.sin(t))
    if i == 0:
        valid[e] = 1


@wp.kernel
def _circle_short_k(seeds: wp.array(dtype=wp.int32), n: int, radius: float,
                    out: wp.array(dtype=wp.vec2f), valid: wp.array(dtype=wp.int32)):
    e, i = wp.tid()
    # the defect: an env with an odd seed never writes its last point
    if not (seeds[e] % 2 == 1 and i == n - 1):
        out[e * n + i] = _circle_point(seeds[e], i, n, radius)
    if i == 0:
        valid[e] = 1


@wp.kernel
def _circle_points_k(seeds: wp.array(dtype=wp.int32), n: int, radius: float,
                     out: wp.array(dtype=wp.vec2f)):
    e, i = wp.tid()
    out[e * n + i] = _circle_point(seeds[e], i, n, radius)   # the defect: no out_valid


@wp.kernel
def _circle_tiled_k(seeds: wp.array(dtype=wp.int32), n: int, radius: float,
                    out: wp.array(dtype=wp.vec2f), valid: wp.array(dtype=wp.int32)):
    t, _lane = wp.tid()
    e = t // n
    i = t - e * n
    out[t] = _circle_point(seeds[e], i, n, radius)
    if i == 0:
        valid[e] = 1


@wp.kernel
def _stadium_k(seeds: wp.array(dtype=wp.int32), n: int, radius: float,
               out: wp.array(dtype=wp.vec2f), valid: wp.array(dtype=wp.int32)):
    # Two semicircles of n/2 points each, joined by two straights: edge (h-1 -> h) and
    # the closing edge (n-1 -> 0), both far longer than the arc steps.
    e, i = wp.tid()
    state = wp.rand_init(seeds[e])
    r = radius * (0.45 + 0.1 * wp.randf(state))
    half = radius * 0.8
    h = n / 2
    if i < h:
        t = -0.5 * wp.pi + wp.pi * float(i) / float(h - 1)
        out[e * n + i] = wp.vec2f(half + r * wp.cos(t), r * wp.sin(t))
    else:
        t = 0.5 * wp.pi + wp.pi * float(i - h) / float(h - 1)
        out[e * n + i] = wp.vec2f(-half + r * wp.cos(t), r * wp.sin(t))
    if i == 0:
        valid[e] = 1


@wp.kernel
def _circle_rejecting_k(seeds: wp.array(dtype=wp.int32), n: int, radius: float,
                        out: wp.array(dtype=wp.vec2f), valid: wp.array(dtype=wp.int32)):
    e, i = wp.tid()
    rejected = seeds[e] % 2 == 1
    if rejected:
        out[e * n + i] = wp.vec2f(wp.nan, wp.nan)
    else:
        out[e * n + i] = _circle_point(seeds[e], i, n, radius)
    if i == 0:
        if rejected:
            valid[e] = 0
        else:
            valid[e] = 1


@wp.struct
class _Staging:
    xy: wp.array(dtype=wp.vec2f)


@wp.kernel
def _circle_struct_k(seeds: wp.array(dtype=wp.int32), n: int, radius: float,
                     staging: _Staging, valid: wp.array(dtype=wp.int32)):
    e, i = wp.tid()
    staging.xy[e * n + i] = _circle_point(seeds[e], i, n, radius)
    if i == 0:
        valid[e] = 1


class _BaseToy(Stage):
    kind = "generator"
    output = "centerline"
    writes = {"xy": "raw.xy", "valid": "gen.valid"}

    @staticmethod
    def _ports(b):
        return (
            b.write("xy", wp.vec2f, per="raw"),
            b.write("valid", wp.int32),
            b.E,
            b.raw,
            _RADIUS * float(b.scale),
        )


class BrokenHostSync(_BaseToy):
    name = "broken.host_sync"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds = b.seed

        def enqueue(ctx):
            if int(seeds.numpy().min()) < -2**31:      # the defect: a host readback
                raise AssertionError("unreachable")
            ctx.launch(_circle_k, (E, N), [seeds, N, radius, xy, ok])
        return enqueue


class BrokenAlloc(_BaseToy):
    name = "broken.alloc"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds, dev = b.seed, str(b.device)

        def enqueue(ctx):
            staging = wp.empty(E * N, dtype=wp.vec2f, device=dev)  # the defect
            ctx.launch(_circle_k, (E, N), [seeds, N, radius, staging, ok])
            ctx.copy(xy, staging)
        return enqueue


class BrokenNan(_BaseToy):
    name = "broken.nan"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds = b.seed

        def enqueue(ctx):
            ctx.launch(_circle_nan_k, (E, N), [seeds, N, radius, xy, ok])
        return enqueue


class BrokenTopology(_BaseToy):
    name = "broken.topology"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds = b.seed
        calls = itertools.count()

        def enqueue(ctx):
            extra = next(calls) % 2               # the defect: dims follow a counter
            ctx.launch(_circle_flat_k, E * N + extra, [seeds, N, E * N, radius, xy, ok])
        return enqueue


class BrokenBatch(_BaseToy):
    name = "broken.batch"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds = b.seed

        def enqueue(ctx):
            ctx.launch(_circle_neighbour_k, (E, N), [seeds, N, E, radius, xy, ok])
        return enqueue


class BrokenImplicitStream(_BaseToy):
    name = "broken.implicit_stream"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds, dev = b.seed, str(b.device)

        def enqueue(ctx):
            # the defect: bypasses ctx and omits stream=
            wp.launch(_circle_k, dim=(E, N),
                      inputs=[seeds, N, radius, xy, ok],
                      device=dev)
        return enqueue


class BrokenStateful(_BaseToy):
    name = "broken.stateful"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds = b.seed
        counter = wp.zeros(1, dtype=wp.int32, device=str(b.device))

        def enqueue(ctx):
            ctx.launch(_circle_offset_k, (E, N), [seeds, counter, N, radius, xy, ok])
            ctx.launch(_bump_k, 1, [counter])     # hidden state, carried to the next call
        return enqueue


class BrokenConstant(_BaseToy):
    name = "broken.constant"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)

        def enqueue(ctx):
            ctx.launch(_circle_constant_k, (E, N), [N, radius, xy, ok])
        return enqueue


class BrokenOpen(_BaseToy):
    name = "broken.open"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds = b.seed

        def enqueue(ctx):
            ctx.launch(_half_circle_k, (E, N), [seeds, N, radius, xy, ok])
        return enqueue


# the defect: staging buffers shared by every generator instance (allocated at
# construction, so no allocation happens on the hot path)
_SHARED: dict = {}


class BrokenGlobalBuffer(_BaseToy):
    name = "broken.global_buffer"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds, dev = b.seed, str(b.device)
        key = (dev, E * N)
        if key not in _SHARED:
            _SHARED[key] = wp.empty(E * N, dtype=wp.vec2f, device=dev)
        staging = _SHARED[key]

        def enqueue(ctx):
            ctx.launch(_circle_k, (E, N), [seeds, N, radius, staging, ok])
            ctx.copy(xy, staging)
        return enqueue


class _SharedStaging:
    """A per-generator scratch object that holds a buffer every instance shares."""

    def __init__(self, buf) -> None:
        self.buf = buf


class BrokenSharedScratch(_BaseToy):
    name = "broken.shared_scratch"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds, dev = b.seed, str(b.device)
        key = ("scratch", dev, E * N)
        if key not in _SHARED:
            _SHARED[key] = wp.empty(E * N, dtype=wp.vec2f, device=dev)
        scratch = _SharedStaging(_SHARED[key])   # the defect: the buffer is shared

        def enqueue(ctx):
            ctx.launch(_circle_k, (E, N), [seeds, N, radius, scratch.buf, ok])
            ctx.copy(xy, scratch.buf)
        return enqueue


class BrokenUnwritten(_BaseToy):
    name = "broken.unwritten"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds = b.seed

        def enqueue(ctx):
            ctx.launch(_circle_short_k, (E, N), [seeds, N, radius, xy, ok])
        return enqueue


class BrokenNoValid(_BaseToy):
    name = "broken.no_valid"

    def build(self, b, p):
        xy, _ok, E, N, radius = self._ports(b)
        seeds = b.seed

        def enqueue(ctx):
            ctx.launch(_circle_points_k, (E, N), [seeds, N, radius, xy])
        return enqueue


class BrokenTiled(_BaseToy):
    name = "broken.tiled"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds, dev = b.seed, str(b.device)

        def enqueue(ctx):
            # the defect: a tiled launch without stream= (lands on Warp's current stream)
            wp.launch_tiled(_circle_tiled_k, dim=[E * N], block_dim=1,
                            inputs=[seeds, N, radius, xy, ok],
                            device=dev)
        return enqueue


class BrokenAssign(_BaseToy):
    name = "broken.assign"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds, dev = b.seed, str(b.device)
        staging = wp.empty(E * N, dtype=wp.vec2f, device=dev)

        def enqueue(ctx):
            ctx.launch(_circle_k, (E, N), [seeds, N, radius, staging, ok])
            xy.assign(staging)            # the defect: a copy on Warp's current stream
        return enqueue


class EdgeStadium(_BaseToy):
    name = "edge.stadium"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds = b.seed

        def enqueue(ctx):
            ctx.launch(_stadium_k, (E, N), [seeds, N, radius, xy, ok])
        return enqueue


class EdgeRejecting(_BaseToy):
    name = "edge.rejecting"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds = b.seed

        def enqueue(ctx):
            ctx.launch(_circle_rejecting_k, (E, N), [seeds, N, radius, xy, ok])
        return enqueue


class EdgeStructScratch(_BaseToy):
    name = "edge.struct_scratch"

    def build(self, b, p):
        xy, ok, E, N, radius = self._ports(b)
        seeds, dev = b.seed, str(b.device)
        staging = _Staging()
        staging.xy = wp.empty(E * N, dtype=wp.vec2f, device=dev)

        def enqueue(ctx):
            ctx.launch(_circle_struct_k, (E, N), [seeds, N, radius, staging, ok])
            ctx.copy(xy, staging.xy)
        return enqueue


BROKEN = {
    "broken.host_sync": (BrokenHostSync, "hot_path.host_sync"),
    "broken.alloc": (BrokenAlloc, "hot_path.allocation"),
    "broken.nan": (BrokenNan, "output.finite"),
    "broken.topology": (BrokenTopology, "hot_path.topology"),
    "broken.batch": (BrokenBatch, "batch_independence"),
    "broken.implicit_stream": (BrokenImplicitStream, "hot_path.stream"),
    "broken.stateful": (BrokenStateful, "statelessness"),
    "broken.constant": (BrokenConstant, "diversity"),
    "broken.open": (BrokenOpen, "output.closed"),
    "broken.global_buffer": (BrokenGlobalBuffer, "hot_path.buffers"),
    "broken.shared_scratch": (BrokenSharedScratch, "hot_path.buffers"),
    "broken.unwritten": (BrokenUnwritten, "output.finite"),
    "broken.no_valid": (BrokenNoValid, "output.shape"),
    "broken.tiled": (BrokenTiled, "hot_path.stream"),
    "broken.assign": (BrokenAssign, "hot_path.stream"),
}

#: Toys that look unusual but honour the contract: every check passes.
EDGE = {
    "edge.stadium": EdgeStadium,
    "edge.rejecting": EdgeRejecting,
    "edge.struct_scratch": EdgeStructScratch,
}

#: The five toys the conformance spec names (the others are extras).
FIVE = ("broken.host_sync", "broken.alloc", "broken.nan", "broken.topology",
        "broken.batch")


def register_broken(reg) -> None:
    """Register every broken toy and every edge toy (a plugin ``register(reg)``)."""
    for stage_cls, _ in BROKEN.values():
        reg.add(stage_cls)
    for stage_cls in EDGE.values():
        reg.add(stage_cls)
