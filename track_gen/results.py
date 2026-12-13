"""The result objects: :class:`Track`, :class:`GateSequence`, :class:`Centerline`, their
:class:`Layout`, the capability protocols and :func:`check_source`.

Every result is flat, fixed-stride device storage: per-point arrays ``[E * stride]``
(NaN past ``count[e]``; int32 ``-1``) and per-env arrays ``[E]``, described by a
:class:`Layout` (``num_envs``, ``stride``, ``device``, ``closed``). Each result class
offers:

- ``validate(need=())``: check every field against the layout (host only); a
  hand-built result with a mismatched field is rejected with a message naming the field
  and the expected shape;
- ``view(e0, e1)``: a zero-copy env slice (kernel-safe: every kernel indexes from the
  view's element 0), e.g. ``TrackGenerator(..., out=big.view(0, 4))`` for mixed batches;
- ``copy_from(src, *, stream=None, ctx=None)``: stream-ordered copies, no allocation,
  capture-safe (the hot-path snapshot);
- ``clone(*, stream=None)``: an owned deep copy (allocates: cold);
- ``alloc(layout, *, attributes=None)``: a fully allocated result in the "no track yet"
  state (cold).

Each protocol is a capability a family of consumers shares, and each consumer checks
the subset of it it reads (``check_source(..., members=...)``), so a utility accepts any
object with those members (a ``Track``, a ``Centerline``, a user's own object):
``HasCenterline`` (``TrackLocalizer``, ``localize.curvature`` / ``speed_profile``),
``HasBand`` (``CollisionChecker``, ``PropSampler``, ``CheckpointSampler``,
``HeightFieldBaker``), ``HasGates`` (a gates-mode ``Course``'s course line),
``HasGateFrames`` (its frame checker, ``CheckpointSet.from_gates``) and
``HasGeneration`` (generation-aware consumers; checked together with another protocol:
``check_source(obj, (HasCenterline, HasGeneration), ...)``), ``HasValidity`` (the per-env
``valid`` flags) and ``HasCheckpoints`` (an ordered checkpoint set: what
``ProgressTracker`` reads). A shipped protocol never changes: a new
capability is a new protocol, composed with the existing ones. The library never relies
on ``isinstance`` against them (their runtime semantics differ across Python versions):
consumers check their source with :func:`check_source`.

Optional reads: a consumer that reads a member only when the source has
it (``valid``: the invalid-env sentinels; ``generation``: the generation-aware
self-reset) names it in ``check_source(..., optional=...)``: a present member is checked
like a required one (same messages), a missing (or ``None``) one is skipped.
"""
from __future__ import annotations

import types
from typing import Protocol, runtime_checkable

import warp as wp

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
import operator
from typing import Any

from ._types.layout import (Layout, _canonical_device, _dtype_name, _fmt_layout,
                            _layout_key)
from ._types.runtime import _is_attr_key
from .exec import _compat
from .exec.context import LaunchContext, _torch_capturing
from .exec.errors import CaptureError

__all__ = [
    "Centerline",
    "GateSequence",
    "HasBand",
    "HasCenterline",
    "HasCheckpoints",
    "HasGateFrames",
    "HasGates",
    "HasGeneration",
    "HasValidity",
    "Layout",
    "Track",
    "check_source",
]


# (field, per, dtype), in dataclass field order; per: "point" ([E*stride]) or "env" ([E]).
_TRACK_SCHEMA = (
    ("outer", "point", wp.vec3f), ("center", "point", wp.vec3f),
    ("inner", "point", wp.vec3f), ("tangent", "point", wp.vec3f),
    ("normal", "point", wp.vec3f), ("arclen", "point", wp.float32),
    ("length", "env", wp.float32), ("valid", "env", wp.int32),
    ("count", "env", wp.int32), ("winding", "env", wp.float32),
    ("truncated", "env", wp.int32), ("generation", "env", wp.int32),
    ("fail_mask", "env", wp.int32), ("half_width", "point", wp.float32),
)
_GATE_SCHEMA = (
    ("position", "point", wp.vec3f), ("tangent", "point", wp.vec3f),
    ("forward", "point", wp.vec3f), ("orientation", "point", wp.quatf),
    ("half_size", "point", wp.float32), ("left", "point", wp.vec3f),
    ("right", "point", wp.vec3f), ("valid", "env", wp.int32),
    ("count", "env", wp.int32), ("generation", "env", wp.int32),
    ("fail_mask", "env", wp.int32),
)
_CENTERLINE_SCHEMA = (
    ("center", "point", wp.vec3f), ("tangent", "point", wp.vec3f),
    ("arclen", "point", wp.float32), ("length", "env", wp.float32),
    ("count", "env", wp.int32), ("valid", "env", wp.int32),
    ("generation", "env", wp.int32),
)
_CENTERLINE_OPTIONAL = frozenset({"generation"})
# Every result member by name (one per-domain / dtype per name across the three schemas):
# what track_gen.results.check_source checks a protocol member against.
_MEMBER_SCHEMA = {name: (per, dt) for schema in (_TRACK_SCHEMA, _GATE_SCHEMA,
                                                 _CENTERLINE_SCHEMA)
                  for name, per, dt in schema}
# Roadmap PR14: a CheckpointSet's per-checkpoint vertical half-opening
# (track_gen.results.HasCheckpoints; the set's other members share the names above).
_MEMBER_SCHEMA["up_half"] = ("point", wp.float32)
# The non-array metadata fields of the result dataclasses.
_RESULT_METADATA = ("fail_bits", "attributes", "layout")
# The attribute dtypes (Track.attributes / GateSequence.attributes).
_ATTR_DTYPES = (wp.float32, wp.int32, wp.vec2f, wp.vec3f)
_ATTR_DTYPES_TEXT = "float32 / int32 / vec2f / vec3f"


def _form(per: str, E: int, S: int) -> str:
    return f"[E*stride] = [{E}*{S}]" if per == "point" else f"[E] = [{E}]"


def _got(arr) -> str:
    if not isinstance(arr, wp.array):
        return type(arr).__name__
    extra = "" if arr.is_contiguous else " (not contiguous)"
    return f"shape {tuple(int(s) for s in arr.shape)} {_dtype_name(arr.dtype)} on " \
           f"{arr.device}{extra}"


def _array_ok(arr, n: int, dtype, dev: str) -> bool:
    return isinstance(arr, wp.array) and arr.ndim == 1 and int(arr.shape[0]) == n \
        and (dtype is None or arr.dtype is dtype) and str(arr.device) == dev \
        and arr.is_contiguous


def _check_flat(arr, owner: str, name: str, per: str) -> None:
    """A result array is flat 1-D storage: name a multi-dimensional one plainly (the
    natural ``[E, S]`` user layout) instead of reporting a shape mismatch."""
    if isinstance(arr, wp.array) and arr.ndim != 1:
        form = "[E*stride]" if per == "point" else "[E]"
        raise ValueError(f"{owner}.{name}: expected a flat 1-D {form} array, got a "
                         f"{arr.ndim}-D array of shape {tuple(int(s) for s in arr.shape)} "
                         f"(flatten it, e.g. arr.reshape((-1,)))")


def _infer_layout(obj, owner: str, schema, prefer: str) -> Layout:
    """``obj``'s layout from the members of ``schema`` only (``(name, per, dtype)``):
    ``E`` from ``count`` when it is one of them (else from the first per-env member),
    ``stride`` from the first per-point member (``prefer`` first; ``1`` when there is
    none: the stride is then undefined), ``closed=True``, the device of the member that
    gave ``E``."""
    names = [n for n, _, _ in schema]
    env_names = (["count"] if "count" in names else []) + \
        [n for n, per, _ in schema if per == "env" and n != "count"]
    for n in env_names:
        _check_flat(getattr(obj, n, None), owner, n, "env")
    key = next((n for n in env_names if isinstance(getattr(obj, n, None), wp.array)), None)
    if key is None:
        want = env_names[0] if env_names else "count"
        raise ValueError(f"{owner}.{want}: expected an [E] wp.array (it gives num_envs), "
                         f"got {type(getattr(obj, want, None)).__name__}")
    ref = getattr(obj, key)
    if int(ref.shape[0]) < 1:
        raise ValueError(f"{owner}.{key}: expected a non-empty [E] array, got "
                         f"{_got(ref)}")
    E = int(ref.shape[0])
    points = [n for n, per, _ in schema if per == "point"]
    order = ([prefer] if prefer in points else []) + [n for n in points if n != prefer]
    for n in order:
        _check_flat(getattr(obj, n, None), owner, n, "point")
    anchor = next((n for n in order if isinstance(getattr(obj, n, None), wp.array)), None)
    S = 1
    if anchor is not None:
        arr = getattr(obj, anchor)
        n = int(arr.shape[0])
        if n < E or n % E:
            raise ValueError(f"{owner}.{anchor}: {n} slots is not a multiple of "
                             f"num_envs={E} ({key} has {E} entries)")
        S = n // E
    return Layout(E, S, str(ref.device), True)


def _check_members(obj, owner: str, layout: Layout, members, *, need=(),
                   consumer: "str | None" = None) -> None:
    """Check each of ``members`` (``(name, per, dtype)``) of ``obj`` against ``layout``:
    a 1-D contiguous array of its dtype, ``[E*stride]`` or ``[E]``, on the layout's
    (canonical) device. ``None`` passes unless the member is in ``need``."""
    E, S = int(layout.num_envs), int(layout.stride)
    dev = _canonical_device(layout.device)
    for name, per, dtype in members:
        arr = getattr(obj, name, None)
        if arr is None:
            if name in need:
                who = consumer or "this consumer"
                raise ValueError(f"{owner}.{name} is None; {who} needs it")
            continue
        _check_flat(arr, owner, name, per)
        n = E * S if per == "point" else E
        if not _array_ok(arr, n, dtype, dev):
            raise ValueError(f"{owner}.{name}: expected a contiguous [{n}] "
                             f"{_dtype_name(dtype)} ({_form(per, E, S)}) array on {dev}, "
                             f"got {_got(arr)}")


def _check_attributes(obj, owner: str, layout: Layout) -> None:
    attrs = getattr(obj, "attributes", None)
    if attrs is None:
        return
    if not isinstance(attrs, Mapping):
        raise ValueError(f"{owner}.attributes: expected a mapping of wp.array, got "
                         f"{type(attrs).__name__}")
    n = int(layout.num_envs) * int(layout.stride)
    dev = _canonical_device(layout.device)
    for key, arr in attrs.items():
        if not _array_ok(arr, n, None, dev) or arr.dtype not in _ATTR_DTYPES:
            raise ValueError(f"{owner}.attributes[{key!r}]: expected a contiguous [{n}] "
                             f"array of {_ATTR_DTYPES_TEXT} on {dev}, got {_got(arr)}")


def _stored_layout(obj, owner: str) -> "Layout | None":
    lay = getattr(obj, "layout", None)
    if lay is not None and not isinstance(lay, Layout):
        raise TypeError(f"{owner}.layout must be a track_gen.Layout or None, got "
                        f"{type(lay).__name__}")
    return lay


def _require_result_storage(self, owner=None) -> None:
    """Reject missing concrete result storage without inspecting or touching arrays."""
    owner = owner or type(self)._RESULT_NAME
    for name in (*[n for n, _, _ in type(self)._SCHEMA], "layout"):
        if getattr(self, name, None) is None:
            raise ValueError(f"{owner}.{name} is None; required result storage")


def _validate(self, need=()) -> Layout:
    """Check every field of this result against its layout; return the layout.

    Track and GateSequence require every array field and a stored :attr:`layout`.
    A Centerline without a layout infers one (``num_envs`` from ``count``, ``stride``
    from the first per-point field, the device of ``count``, ``closed=True``;
    nothing is mutated). Every array field present must be a contiguous 1-D array
    of its dtype, ``[E * stride]`` (per point) or
    ``[E]`` (per env), on the layout's device (compared canonically: ``"cuda"`` ==
    ``"cuda:0"``), and every ``attributes`` entry a contiguous ``[E * stride]``
    float32 / int32 / vec2f / vec3f array on that device. Host only (a few
    microseconds): no device work, safe inside a capture.

    Args:
        need: Field names that must not be ``None`` (for an optional Centerline
            field a consumer reads). Track and GateSequence require all arrays.

    Returns:
        The stored :class:`~track_gen.results.Layout`, or an inferred Centerline layout.

    Raises:
        ValueError: the first field that does not match, naming it and the expected
            shape (e.g. ``Track.inner: expected a contiguous [3072] vec3f
            ([E*stride] = [8*384]) array on cpu, got shape (3064,) vec3f on cpu``); a
            required Track/GateSequence array or layout that is ``None``; a field
            of ``need`` that is ``None``; a ``count`` that is not an array.
        TypeError: :attr:`layout` is neither a ``Layout`` nor ``None``.
    """
    return _validate_against(self, need, None, None)


def _validate_against(self, need, _owner: "str | None",
                      _layout: "Layout | None", _consumer: "str | None" = None) -> Layout:
    """:meth:`validate`, naming the result ``_owner`` in messages (``"out"`` for the
    planner's ``out=`` check) and against ``_layout`` (the Program's) when given: a
    stored layout must then equal it (canonical device). ``_consumer`` names who needs
    a ``need`` field that is ``None``."""
    cls = type(self)
    owner = _owner or cls._RESULT_NAME
    if getattr(cls, "_REQUIRED_STORAGE", False):
        _require_result_storage(self, owner)
    if isinstance(need, str):
        need = (need,)
    stored = _stored_layout(self, owner)
    if _layout is not None and stored is not None and \
            _layout_key(stored) != _layout_key(_layout):
        raise ValueError(f"{owner}: a {cls._RESULT_NAME} for {_fmt_layout(stored)}; this "
                         f"pipeline writes {_fmt_layout(_layout)}")
    lay = _layout if _layout is not None else stored
    if lay is None:
        lay = _infer_layout(self, owner, cls._SCHEMA, cls._ANCHOR)
    unknown = [n for n in need if n not in {f for f, _, _ in cls._SCHEMA}]
    if unknown:
        raise ValueError(f"{cls._RESULT_NAME}.validate(need=...): unknown fields "
                         f"{unknown}")
    if not isinstance(getattr(self, "count", None), wp.array):
        raise ValueError(f"{owner}.count: expected an [E] int32 wp.array, got "
                         f"{type(getattr(self, 'count', None)).__name__}")
    _check_members(self, owner, lay, cls._SCHEMA, need=tuple(need), consumer=_consumer)
    _check_attributes(self, owner, lay)
    return lay


def _check_env_range(name: str, e0, e1, E: int) -> "tuple[int, int]":
    for v in (e0, e1):
        if isinstance(v, bool):
            raise TypeError(f"{name}.view(): env indices must be ints, got {v!r}")
    try:
        a, b = operator.index(e0), operator.index(e1)
    except TypeError:
        raise TypeError(f"{name}.view(): env indices must be ints, got {e0!r}, "
                        f"{e1!r}") from None
    if not (0 <= a <= E and 0 <= b <= E):
        raise IndexError(f"{name}.view({a}, {b}): env range outside [0, {E})")
    if a >= b:
        raise IndexError(f"{name}.view({a}, {b}): empty env range: need e0 < e1")
    return int(a), int(b)


def _view(self, e0: int, e1: int):
    """A zero-copy view of envs ``[e0, e1)`` of this result.

    Every array is a slice of this result's array (per point ``[e0 * stride : e1 *
    stride]``, per env ``[e0 : e1]``): the same memory, read and written in place, and
    kept alive by the view. ``None`` fields stay ``None``; ``attributes`` are sliced
    alike; ``fail_bits`` is shared; ``layout`` is ``Layout(e1 - e0, stride, device,
    closed)``. A view is a result like any other: every TrackGen kernel indexes it from
    its own element 0, so it can be generated into (``TrackGenerator(..., out=
    big.view(0, 4))``: mixed batches), consumed by the utilities, copied, cloned and
    viewed again. No device work and no allocation: callable inside a capture.

    Raises:
        IndexError: unless ``0 <= e0 < e1 <= num_envs``.
        TypeError: non-integer indices.
        ValueError: this result does not validate (:meth:`validate`).
    """
    lay = self.validate()
    E, S = int(lay.num_envs), int(lay.stride)
    a, b = _check_env_range(type(self)._RESULT_NAME, e0, e1, E)
    kw = {}
    for name, per, _ in type(self)._SCHEMA:
        arr = getattr(self, name, None)
        if arr is None:
            kw[name] = None
        elif per == "point":
            kw[name] = arr[a * S:b * S]
        else:
            kw[name] = arr[a:b]
    if hasattr(self, "attributes"):
        kw["attributes"] = types.MappingProxyType(
            {k: v[a * S:b * S] for k, v in dict(self.attributes or {}).items()})
    if hasattr(self, "fail_bits"):
        kw["fail_bits"] = self.fail_bits
    kw["layout"] = Layout(b - a, S, _canonical_device(lay.device), lay.closed)
    out = dataclasses.replace(self, **kw)
    out._env_offset = int(getattr(self, "_env_offset", 0)) + a
    out._producer_stream = getattr(self, "_producer_stream", None)
    return out


def _span(arr) -> "tuple[int, int]":
    p = int(arr.ptr or 0)
    return p, p + int(arr.shape[0]) * int(wp.types.type_size_in_bytes(arr.dtype))


def _copy_pairs(self, src) -> list:
    """The ``(name, dst, src)`` copies of ``self.copy_from(src)`` (checked)."""
    cls = type(self)
    name = cls._RESULT_NAME
    pairs = []
    for f, _, _ in cls._SCHEMA:
        d = getattr(self, f, None)
        if d is None:
            continue
        s = getattr(src, f, None)
        if s is None:
            raise ValueError(f"{name}.copy_from: src.{f} is None, but this {name} holds "
                             f"{f}")
        pairs.append((f, d, s))
    mine = dict(getattr(self, "attributes", None) or {})
    theirs = dict(getattr(src, "attributes", None) or {})
    for k, d in mine.items():
        s = theirs.get(k)
        if s is None:
            raise ValueError(f"{name}.copy_from: src has no attribute {k!r} "
                             f"(attributes: {sorted(theirs)})")
        if s.dtype is not d.dtype:
            raise ValueError(f"{name}.copy_from: attributes[{k!r}] is "
                             f"{_dtype_name(d.dtype)} here, {_dtype_name(s.dtype)} in "
                             f"src")
        pairs.append((f"attributes[{k!r}]", d, s))
    out = []
    for f, d, s in pairs:
        if d is s:
            continue
        (d0, d1), (s0, s1) = _span(d), _span(s)
        if (d0, d1) == (s0, s1):
            continue                       # the same memory: nothing to copy
        if d0 < s1 and s0 < d1:
            raise ValueError(f"{name}.copy_from: {f} partially overlaps src.{f} (a view "
                             f"of the same memory at another env offset)")
        out.append((f, d, s))
    return out


def _copy_from(self, src, *, stream=None, ctx=None) -> None:
    """Copy every field this result holds from ``src`` (same class, same layout).

    One stream-ordered device copy per held field (a field ``None`` here is skipped)
    and per ``attributes`` key of this result (``src`` may hold more keys). No
    allocation and no host sync, so it is the hot-path form of a snapshot (copy into a
    preallocated :meth:`alloc` result) and it records into a caller's capture (memcpy
    nodes). Host metadata (``fail_bits``, ``layout``) is not copied. ``t.copy_from(t)``
    is a no-op.

    The copies run on ``ctx``, else ``stream=`` > an ambient ``LaunchContext.scope`` >
    the stream that produced ``src`` (the generator's constructor ``stream=``) > an
    enclosing torch capture > Warp's current stream. ``copy_from`` only knows the
    producer's DEFAULT stream: pass the stream you generated on (or order the streams
    with events) when a generation ran elsewhere.

    Args:
        src: A result of the same class (``Track`` / ``GateSequence`` /
            ``Centerline``).
        stream: Optional ``wp.Stream`` (or ``"torch"``).
        ctx: Optional :class:`~track_gen.exec.LaunchContext` (not with ``stream=``).

    Raises:
        TypeError: ``src`` is not of this result class; ``stream=`` and ``ctx=``
            together.
        ValueError: either side does not validate; the layouts differ (canonical
            device); a field held here is ``None`` in ``src``; an attribute key here is
            missing from ``src`` or has another dtype; a partial overlap of a field
            with its source.
    """
    cls = type(self)
    base = cls._RESULT_BASE
    name = cls._RESULT_NAME
    if not isinstance(src, base):
        raise TypeError(f"{name}.copy_from: src must be a {name}, got "
                        f"{type(src).__name__}")
    if stream is not None and ctx is not None:
        raise TypeError("pass either stream= or ctx=, not both")
    a = self.validate()
    b = src.validate()
    if _layout_key(a) != _layout_key(b):
        raise ValueError(f"{name}.copy_from: layouts differ: this {name} is "
                         f"{_fmt_layout(a)}, src is {_fmt_layout(b)}")
    pairs = _copy_pairs(self, src)
    if ctx is None:
        ctx = LaunchContext.for_call(_canonical_device(a.device), stream,
                                     default=getattr(src, "_producer_stream", None))
    for _, d, s in pairs:
        ctx.copy(d, s)


def _refuse_capture(dev, ctxs, what: str, message: "str | None" = None) -> None:
    """``CaptureError`` when an allocation on Warp's current stream (or the work of
    ``ctxs``) would land in a capture (``message``: the error text)."""
    capturing = any(c.capturing for c in ctxs)
    if dev.is_cuda:
        capturing = capturing or wp.get_stream(dev).is_capturing or \
            _torch_capturing(dev) is not None
    else:
        capturing = capturing or _compat.cpu_capture_active(dev)
    if capturing:
        raise CaptureError(message or (
            f"{what} allocates on Warp's current stream: call it outside any capture "
            f"(inside one, copy_from into a preallocated result, e.g. from "
            f"{what.split('.')[0]}.alloc)"))


def _empty_like(self, lay: Layout, dev):
    kw = {}
    E, S = int(lay.num_envs), int(lay.stride)
    for name, per, dtype in type(self)._SCHEMA:
        arr = getattr(self, name, None)
        kw[name] = None if arr is None else wp.empty(E * S if per == "point" else E,
                                                     dtype=dtype, device=dev)
    if hasattr(self, "attributes"):
        kw["attributes"] = {k: wp.empty(E * S, dtype=v.dtype, device=dev)
                            for k, v in dict(self.attributes or {}).items()}
    if hasattr(self, "fail_bits"):
        kw["fail_bits"] = self.fail_bits
    kw["layout"] = Layout(E, S, str(dev), lay.closed)
    return dataclasses.replace(self, **kw)


def _clone(self, *, stream=None):
    """A fully-owned deep copy (new memory for every held field and attribute).

    COLD: allocates and blocks every call (use :meth:`copy_from` into a preallocated
    :meth:`alloc` result on a hot path). Allocated and copied on Warp's CURRENT stream
    (where ``wp.empty`` allocates), then a host wait on that stream: the clone is
    complete when it returns, so it is safe to read or write on ANY stream right away
    (``.numpy()``, a utility, ``copy_from`` on a generator's stream). When the result
    was produced on another stream (``stream=``, else an ambient scope, else the
    generator's constructor ``stream=``), Warp's current stream first waits on it.
    ``None`` fields stay ``None``, ``attributes`` are copied, ``fail_bits`` is shared
    (an immutable mapping), ``layout`` is set; the class (a subclass) is kept.

    Args:
        stream: The stream that PRODUCED this result (``wp.Stream`` or ``"torch"``),
            e.g. ``track = gen.generate(stream=s, sync=False);
            snap = track.clone(stream=s)``.

    Raises:
        track_gen.exec.CaptureError: inside any capture (Warp CPU / CUDA or torch),
            before allocating; inside a graph, ``copy_from`` into a preallocated
            :meth:`alloc` result instead.
        ValueError: this result does not validate (a malformed hand-built result).
    """
    lay = self.validate()
    dev = wp.get_device(lay.device)
    producer = LaunchContext.for_call(dev, stream,
                                      default=getattr(self, "_producer_stream", None))
    current = LaunchContext.current(dev)
    _refuse_capture(dev, (producer, current), f"{type(self)._RESULT_NAME}.clone()")
    out = _empty_like(self, lay, dev)
    if dev.is_cuda and producer.stream is not None and current.stream is not None and \
            int(producer.stream.cuda_stream or 0) != int(current.stream.cuda_stream or 0):
        current.stream.wait_stream(producer.stream)
    out.copy_from(self, ctx=current)
    if dev.is_cuda:
        # The memory was handed out in the current stream's order: complete the copies
        # (and that stream's earlier work on recycled blocks) before any other stream
        # touches the clone.
        _compat.stream_synchronize(current.stream)
    return out


# The padding of an allocated result: per point NaN (int32: -1), per env 0.
def _padding(per: str, dtype):
    nan = float("nan")
    if per == "env":
        return 0 if dtype is wp.int32 else 0.0
    if dtype is wp.int32:
        return -1
    if dtype is wp.float32:
        return nan
    if dtype is wp.quatf:
        return wp.quatf(nan, nan, nan, nan)
    if dtype is wp.vec2f:
        return wp.vec2f(nan, nan)
    return wp.vec3f(nan, nan, nan)


def _alloc(cls, layout: Layout, *, attributes=None):
    """A result with every field allocated, in the "no track yet" state.

    Per-point fields (and attributes) hold their padding (NaN; ``-1`` for int32),
    ``count`` / ``valid`` / ``truncated`` / ``generation`` / ``fail_mask`` are 0,
    ``length`` / ``winding`` 0; ``layout`` is ``layout`` with the canonical device;
    ``fail_bits`` is empty. Allocation and fills run on Warp's CURRENT stream (like
    ``wp.full``), then a host wait on it: the result is complete when it returns, so it
    can be read or written on ANY stream right away (``snap.copy_from(track)`` on a
    generator's stream, ``TrackGenerator(..., out=big.view(0, 4), stream=s)``).
    COLD: allocates and blocks.

    Args:
        layout: The :class:`~track_gen.results.Layout` (``num_envs``, ``stride``,
            ``device``, ``closed``).
        attributes: Optional ``{key: dtype}`` of ``attributes`` to allocate (``Track``
            and ``GateSequence``): ``key`` a plugin key ``"<package>.<name>"``, ``dtype``
            ``wp.float32``, ``wp.int32``, ``wp.vec2f`` or ``wp.vec3f`` (or its name,
            ``"float32"``, as in ``ExternalParams.attributes``).

    Raises:
        TypeError: ``layout`` is not a ``Layout``; an attribute dtype outside the
            four; ``attributes`` on a ``Centerline``.
        ValueError: an attribute key that is not ``"<package>.<name>"``.
        track_gen.exec.CaptureError: inside a capture (before allocating).
    """
    if not isinstance(layout, Layout):
        raise TypeError(f"{cls._RESULT_NAME}.alloc: layout must be a track_gen.Layout, "
                        f"got {type(layout).__name__}")
    attrs = dict(attributes or {})
    has_attrs = "attributes" in {f.name for f in dataclasses.fields(cls)}
    if attrs and not has_attrs:
        raise TypeError(f"{cls._RESULT_NAME}.alloc: a {cls._RESULT_NAME} has no "
                        f"attributes")
    by_name = {_dtype_name(dt): dt for dt in _ATTR_DTYPES}
    for k, dt in list(attrs.items()):
        if not isinstance(k, str) or not k:
            raise TypeError(f"{cls._RESULT_NAME}.alloc: attribute keys are non-empty "
                            f"strings, got {k!r}")
        if not _is_attr_key(k):
            raise ValueError(f"{cls._RESULT_NAME}.alloc: attribute key {k!r} must be a "
                             f"plugin key '<package>.<name>' (e.g. 'acme.grip')")
        if isinstance(dt, str) and dt in by_name:
            attrs[k] = dt = by_name[dt]
        if dt not in _ATTR_DTYPES:
            got = f"the str {dt!r}" if isinstance(dt, str) else _dtype_name(dt)
            raise TypeError(f"{cls._RESULT_NAME}.alloc: attributes[{k!r}] must be "
                            f"{_ATTR_DTYPES_TEXT} (a wp dtype or its name), got {got}")
    dev = wp.get_device(layout.device)
    ctx = LaunchContext.current(dev)
    _refuse_capture(dev, (ctx,), f"{cls._RESULT_NAME}.alloc()")
    E, S = int(layout.num_envs), int(layout.stride)
    kw = {}
    for name, per, dtype in cls._SCHEMA:
        arr = wp.empty(E * S if per == "point" else E, dtype=dtype, device=dev)
        ctx.fill(arr, _padding(per, dtype))
        kw[name] = arr
    if has_attrs:
        out_attrs = {}
        for k, dt in attrs.items():
            arr = wp.empty(E * S, dtype=dt, device=dev)
            ctx.fill(arr, _padding("point", dt))
            out_attrs[k] = arr
        kw["attributes"] = out_attrs
    if "fail_bits" in {f.name for f in dataclasses.fields(cls)}:
        kw["fail_bits"] = {}
    kw["layout"] = Layout(E, S, str(dev), layout.closed)
    if dev.is_cuda:
        # Complete the fills (and the current stream's earlier work on recycled blocks)
        # before another stream writes the result: it is usable on any stream.
        _compat.stream_synchronize(ctx.stream)
    return cls(**kw)


@dataclass
class GateSequence:
    """Batched fixed-stride gate result returned by ``GateGenerator``.

    Gate pose arrays are flat ``[E * max_gates]`` ``vec3f`` buffers; reshape via
    ``wp.to_torch(...).view(E, max_gates, 3)``. ``count[e]`` gives the real gate
    count for environment ``e`` and slots ``i >= count[e]`` are NaN-padded (any
    NaN component marks a padded slot). Each real slot's ``z`` follows the
    configured elevation stage (``presets.gates(elevation=...)``); it is 0 only for the default
    ``"flat"`` profile at ``z_base=0``.

    .. warning::

        ``GateGenerator.generate()`` returns the SAME ``GateSequence`` instance on
        every call and overwrites its buffers in place.  A reference held across two
        ``generate()`` calls will see mutated data.  Call ``GateSequence.clone()`` to
        obtain a fully-owned deep copy before the next call.

    Methods (see :mod:`track_gen.results`): :meth:`validate` (check every
    field against the layout), :meth:`view` (a zero-copy env slice, e.g. ``out=`` of a
    mixed batch), :meth:`copy_from` (stream-ordered copies, no allocation),
    :meth:`clone` (an owned copy; allocates) and :meth:`alloc` (a fully allocated
    result).

    Construction requires all concrete arrays and layout and rejects explicit None;
    :meth:`validate` checks their shape, dtype and device. Metadata mappings can be
    omitted and start empty.

    Attributes
    ----------
    position : wp.array
        Flat ``[E * max_gates]`` ``vec3f`` gate centres.  Reshape via
        ``wp.to_torch(...).view(E, max_gates, 3)``.  Slots ``i >= count[e]`` are
        NaN-padded.
    tangent : wp.array
        Flat ``[E * max_gates]`` ``vec3f`` unit tangent vectors at each gate centre.
        NaN-padded past ``count[e]``.
    forward : wp.array
        Flat ``[E * max_gates]`` ``vec3f`` unit pose forward (x-axis of
        ``orientation``): the physical gate-plane normal used for pass detection;
        equals ``tangent`` for ``full_tangent`` and for planar ``yaw_only`` gates,
        the horizontal projection of ``tangent`` for sloped ``yaw_only`` gates;
        NaN-padded past ``count[e]``.
    orientation : wp.array
        Flat ``[E * max_gates]`` ``quatf`` gate poses (``wp.quatf(x, y, z, w)``):
        local x = gate forward, y = left, z = up. Default frames are roll-free;
        ``gate_frames.posed`` additionally applies the generator-provided roll.
        NaN-padded past ``count[e]``.
    half_size : wp.array
        Flat ``[E * max_gates]`` ``float32`` square-opening half-extents
        (``0.5 * gate_width``, or the generator's own when it provides
        ``half_size``).  NaN-padded past ``count[e]``.
    left : wp.array
        Flat ``[E * max_gates]`` ``vec3f`` left gate endpoints
        (``position + half_size * left_axis``).  NaN-padded past ``count[e]``.
    right : wp.array
        Flat ``[E * max_gates]`` ``vec3f`` right gate endpoints
        (``position - half_size * left_axis``).  NaN-padded past ``count[e]``.
    valid : wp.array
        ``[E]`` ``int32`` environment validity flags (0 or 1).  Convert to a boolean
        tensor via ``wp.to_torch(...).bool()``.
    count : wp.array
        ``[E]`` ``int32`` real gate counts per env.  All other arrays are NaN-padded
        for slots ``i >= count[e]``.
    generation : wp.array
        ``[E]`` ``int32``: the seed epoch (``GateGenerator.seeds.epoch``) each
        env's current gates were built at.  ``0`` until the first advance.  It is
        the epoch, not a change counter: a reseed at the same epoch
        (``rng.set_seeds_warp``, ``Course.generate(seeds=...)``) does not change
        it, and after ``seeds.reset_epoch()`` the same values come back.  Only
        while epochs are advanced and nothing reseeds or resets them does it
        change exactly when an env gets a NEW sequence
        (``generate(advance=True, ...)`` / ``Course.regenerate(advance=True,
        ...)``), so that comparing it on device to a stored copy detects every
        regeneration. Required also on a GateSequence built by hand.
    fail_mask : wp.array
        ``[E]`` ``int32`` per-env fail bitmask: bit ``i`` set means check ``i``
        failed (``fail_bits`` names the bits: ``validity.gate_default``'s 0-5 are
        ``count``, ``finite``, ``tangent``, ``spacing``, ``crossing``, ``grade``;
        plugin checks own 16-30). ``valid[e] == (fail_mask[e] == 0)``.
        Required also on a GateSequence built by hand.
    fail_bits : Mapping[str, int]
        ``name -> bit index`` of every bit of ``fail_mask`` the pipeline assigns
        (``GateGenerator.program.fail_bits``); the crossing / grade bits are named
        even when their check is off (then never set).  Empty on a ``GateSequence``
        built elsewhere.
    attributes : Mapping[str, wp.array]
        The per-gate attributes the pipeline exports, keyed by the channel name
        without its domain prefix (``anchors.acme.tag`` / ``gates.acme.tag`` ->
        ``"acme.tag"``): flat ``[E * max_gates]`` arrays, NaN (floats) / ``-1``
        (int32) past ``count[e]``.  Best effort: an attribute with no path to the gate
        slots (a non-``raw`` order, a plugin stations stage, a channel a stage writes
        on the centerline, e.g. an elevation with ``elevation_on="centerline"``) is
        left out (``GateGenerator.program.attributes`` lists what is there).  Empty
        unless a stage exports one.
    layout : Layout
        The required batch :class:`~track_gen.results.Layout` (``stride`` =
        ``max_gates``), including on a GateSequence built by hand. Use :meth:`alloc`
        to allocate every concrete array for a layout.
    """

    position: wp.array
    tangent: wp.array
    forward: wp.array
    orientation: wp.array
    half_size: wp.array
    left: wp.array
    right: wp.array
    valid: wp.array
    count: wp.array
    generation: wp.array
    fail_mask: wp.array
    layout: Layout
    fail_bits: Mapping[str, int] = field(default_factory=dict)
    attributes: Mapping[str, wp.array] = field(default_factory=dict)

    _RESULT_NAME = "GateSequence"
    _SCHEMA = _GATE_SCHEMA
    _OPTIONAL = frozenset()
    _REQUIRED_STORAGE = True
    __post_init__ = _require_result_storage
    _ANCHOR = "position"
    validate = _validate
    view = _view
    copy_from = _copy_from
    clone = _clone
    alloc = classmethod(_alloc)


@dataclass
class Track:
    """Final batched result of the track generation pipeline.

    All boundary arrays are index-aligned: ``outer[i]``, ``center[i]`` and
    ``inner[i]`` share a single cross-section normal. ``half_width[i]`` is the band's
    half-width there (``‖outer[i] - center[i]‖`` in plan view).
    Fields are ``wp.array``; convert at the boundary via the wp bridge.

    .. warning::

        ``TrackGenerator.generate()`` returns the SAME ``Track`` instance on every
        call and overwrites its buffers in place.  A reference held across two
        ``generate()`` calls will see mutated data.  Call ``Track.clone()`` to obtain
        a fully-owned deep copy before the next call (or ``copy_from`` into a
        preallocated ``Track.alloc`` result: no allocation, capture-safe).

    Methods (see :mod:`track_gen.results`): :meth:`validate` (check every
    field against the layout), :meth:`view` (a zero-copy env slice, e.g. ``out=`` of a
    mixed batch), :meth:`copy_from` (stream-ordered copies, no allocation: the hot-path
    snapshot), :meth:`clone` (an owned copy; allocates) and :meth:`alloc` (a fully
    allocated result).

    Construction requires all concrete arrays and layout and rejects explicit None;
    :meth:`validate` checks their shape, dtype and device. Metadata mappings can be
    omitted and start empty.

    Attributes
    ----------
    outer : wp.array
        Flat ``[E * N_max]`` ``vec3f`` outer boundary points.  Each real point's
        ``z`` follows the configured elevation stage (``presets.track(elevation=...)``)
        — 0 only for the default ``"flat"`` profile at ``z_base=0`` — and shares the
        ``center`` point's altitude at the same index (level cross-sections;
        see :doc:`/tracks-25d`).  Reshape via
        ``wp.to_torch(...).view(E, N_max, 3)``.  Points at ``i >= count[e]`` are
        NaN-padded (NaN xy; z carries the flat path's ``z_base``, 0 by
        default).
    center : wp.array
        Flat ``[E * N_max]`` ``vec3f`` centerline points.  ``z`` follows the
        configured elevation stage (see ``outer``).  Reshape via
        ``wp.to_torch(...).view(E, N_max, 3)``.  Index-aligned with ``outer`` and
        ``inner``; ``‖outer[i] - center[i]‖`` gives the per-point half-width
        (an XY-plane distance: level cross-sections share a Z, so the vertical
        component cancels).  Points at ``i >= count[e]`` are NaN-padded.
    inner : wp.array
        Flat ``[E * N_max]`` ``vec3f`` inner boundary points.  ``z`` follows the
        configured elevation stage (see ``outer``).  Reshape
        via ``wp.to_torch(...).view(E, N_max, 3)``.  Points at ``i >= count[e]``
        are NaN-padded.
    tangent : wp.array
        Flat ``[E * N_max]`` ``vec3f`` unit tangent vectors at each centerline
        point.  For the default ``"flat"`` profile this is the planar tangent
        (``z = 0``) from central differences over the 2D centerline; for a
        non-flat ``z_profile`` it is instead a true 3D central difference over
        the LIFTED centerline (see :doc:`/tracks-25d`).  NaN-padded past
        ``count[e]``.
    normal : wp.array
        Flat ``[E * N_max]`` ``vec3f`` unit left-normals at each centerline point —
        still the planar left-normal, always ``z = 0``, computed as
        ``normal = (-tangent2d.y, tangent2d.x, 0)`` (the PLAN-VIEW tangent rotated
        +90° about +z) BEFORE the elevation lift.  For a non-flat ``z_profile`` this
        predates the 3D recompute described under ``tangent``: the two fields are
        no longer literally related by that rotation formula (``normal``'s XY
        direction still matches ``tangent``'s XY projection, but ``tangent`` is
        unit-length in 3D, so its XY projection alone is sub-unit and rotating it
        will not reproduce a unit ``normal``).  Which boundary it faces is
        winding-dependent (see ``winding``): it points toward
        ``outer`` for clockwise loops and toward ``inner`` for counter-clockwise
        loops.  The ``outer``/``inner`` split itself is winding-agnostic (assigned by
        signed-area magnitude), so use ``outer``/``inner`` — not the normal's sign —
        to identify the boundaries.  NaN-padded past ``count[e]``.
    arclen : wp.array
        Flat ``[E * N_max]`` ``float32`` cumulative arc length along the centerline
        at each point.  For the default ``"flat"`` profile this is the plan-view
        (2D) arc length; for a non-flat ``z_profile`` it is the true 3D arc length
        of the LIFTED centerline (strictly >= the plan-view length whenever the
        profile is non-constant; see :doc:`/tracks-25d`).  Reshape via
        ``wp.to_torch(...).view(E, N_max)``.  NaN-padded past ``count[e]``.
    length : wp.array
        ``[E]`` ``float32`` total arc length (perimeter) of each track's centerline
        loop — plan-view for the default ``"flat"`` profile, true 3D length
        otherwise (see ``arclen``).
    valid : wp.array
        ``[E]`` ``int32`` environment validity flags (0 or 1).  A track is valid
        when: turning number ≈ 1, no NaN points, width floor exceeded everywhere,
        minimum thickness ≥ ``(1 − relax_tol) * half_width``, the track was not
        truncated at ``N_max`` (see ``truncated``), and (when
        ``validity_border_check=True``) zero border self-intersections.  Convert via
        ``wp.to_torch(...).bool()``.
    count : wp.array
        ``[E]`` ``int32`` real point counts, derived from constant-spacing resampling
        as ``count[e] = floor(perimeter / spacing) + 1``, capped at ``N_max``.  All
        other arrays are NaN-padded for indices ``i >= count[e]``.
    winding : wp.array
        ``[E]`` ``float32`` signed loop winding: ``+1.0`` for a counter-clockwise
        centerline, ``-1.0`` for clockwise (the sign of the loop's signed area), and
        ``0.0`` for degenerate/empty loops.  Winding is generator-dependent (bezier
        and hull wind clockwise; polar, voronoi and checkpoint wind counter-clockwise),
        so this field lets a consumer orient itself: for a CCW loop ``outer`` lies to
        the right of increasing arc length, for a CW loop to the left.
    truncated : wp.array
        ``[E]`` ``int32`` N_max truncation flags (0 or 1), written on device by the
        constant-spacing resample.  ``1`` means the loop needed more than ``N_max``
        points (``floor(perimeter / spacing) + 1 > N_max``), so ``count[e]`` was
        clamped to ``N_max`` and the tail of the loop was dropped; such envs always
        have ``valid == 0``.  Increase ``N_max`` (or ``spacing``) if any are set.
        Required also on a Track built by hand.
    generation : wp.array
        ``[E]`` ``int32``: the seed epoch (``TrackGenerator.seeds.epoch``) each
        env's current track was built at.  ``0`` until the first advance.  It is
        the epoch, not a change counter: a reseed at the same epoch
        (``rng.set_seeds_warp``, ``Course.generate(seeds=...)``) does not change
        it, and after ``seeds.reset_epoch()`` the same values come back.  Only
        while epochs are advanced and nothing reseeds or resets them does it
        change exactly when an env gets a NEW track
        (``generate(advance=True, ...)`` / ``Course.regenerate(advance=True,
        ...)``), so that comparing it on device to a stored copy detects every
        regeneration. Required also on a Track built by hand.
    fail_mask : wp.array
        ``[E]`` ``int32`` per-env fail bitmask: bit ``i`` set means check ``i``
        failed (``fail_bits`` names the bits: the built-in checks' 0-7 are
        ``generator``, ``turning``, ``finite``, ``thickness``, ``w_floor``,
        ``border``, ``grade``, ``truncation``; plugin checks own 16-30).
        ``valid[e] == (fail_mask[e] == 0)``. Required also on a Track built by hand.
    fail_bits : Mapping[str, int]
        ``name -> bit index`` of every bit of ``fail_mask`` the pipeline assigns
        (``TrackGenerator.program.fail_bits``); the border / grade bits are named
        even when their check is off (then never set).  Empty on a ``Track`` built
        elsewhere.
    half_width : wp.array
        Flat ``[E * N_max]`` ``float32`` half-width of the band at each centerline
        point (the offset's: ``‖outer[i] - center[i]‖`` in plan view), NaN past
        ``count[e]``.  The constant ``half_width`` of the config on every real point
        at constant width (``width.constant``); the per-point width of a width stage
        or a generator that provides one otherwise. Required on every Track;
        a pipeline without an offset stage retains an all-NaN array.
    attributes : Mapping[str, wp.array]
        The per-point attributes the pipeline exports (``StageBuilder.write(...,
        export=True)``), keyed by the channel name without its domain prefix
        (``raw.acme.surface_id`` -> ``"acme.surface_id"``): flat ``[E * N_max]``
        arrays of the attribute's dtype, carried to the final points with its
        ``interp`` policy, NaN (floats) / ``-1`` (int32) past ``count[e]``.  Stable
        pointers for the generator's lifetime.  Empty unless a stage exports one
        (``TrackGenerator.program.attributes`` describes them).
    layout : Layout
        The required batch :class:`~track_gen.results.Layout` (``num_envs``,
        ``stride`` = ``N_max``, ``device``, ``closed``), including on a Track built
        by hand. Use :meth:`alloc` to allocate every concrete array for a layout.
    """

    outer: wp.array
    center: wp.array
    inner: wp.array
    tangent: wp.array
    normal: wp.array
    arclen: wp.array
    length: wp.array
    valid: wp.array
    count: wp.array
    winding: wp.array
    truncated: wp.array
    generation: wp.array
    fail_mask: wp.array
    half_width: wp.array
    layout: Layout
    fail_bits: Mapping[str, int] = field(default_factory=dict)
    attributes: Mapping[str, wp.array] = field(default_factory=dict)

    _RESULT_NAME = "Track"
    _SCHEMA = _TRACK_SCHEMA
    _OPTIONAL = frozenset()
    _REQUIRED_STORAGE = True
    __post_init__ = _require_result_storage
    _ANCHOR = "center"
    validate = _validate
    view = _view
    copy_from = _copy_from
    clone = _clone
    alloc = classmethod(_alloc)


@dataclass
class Centerline:
    """A batched closed 3D centerline without a road band.

    What a gates-mode ``Course`` threads through its gates
    (``course.course_line.centerline``; the course line is internal to ``Course`` in
    0.x): the members a centerline consumer reads
    (:class:`~track_gen.results.HasCenterline`: ``TrackLocalizer``,
    ``localize.curvature`` / ``speed_profile``), with the same flat storage as a
    :class:`~track_gen.results.Track`: per-point arrays ``[E * stride]`` (NaN past
    ``count[e]``), per-env arrays ``[E]``.

    Attributes:
        center: ``[E * stride]`` ``vec3f`` centerline points.
        tangent: ``[E * stride]`` ``vec3f`` unit tangents.
        arclen: ``[E * stride]`` ``float32`` cumulative arc length.
        length: ``[E]`` ``float32`` loop length.
        count: ``[E]`` ``int32`` real point counts.
        valid: ``[E]`` ``int32`` validity flags (0 / 1).
        generation: ``[E]`` ``int32`` generation epoch, or ``None``.
        layout: Its :class:`~track_gen.results.Layout` (``None`` on one built by hand:
            :meth:`validate` infers it).
    """

    center: wp.array
    tangent: wp.array
    arclen: wp.array
    length: wp.array
    count: wp.array
    valid: wp.array
    generation: "wp.array | None" = None
    layout: "Layout | None" = None

    _RESULT_NAME = "Centerline"
    _SCHEMA = _CENTERLINE_SCHEMA
    _OPTIONAL = _CENTERLINE_OPTIONAL
    _ANCHOR = "center"
    validate = _validate
    view = _view
    copy_from = _copy_from
    clone = _clone
    alloc = classmethod(_alloc)


GateSequence._RESULT_BASE = GateSequence
Track._RESULT_BASE = Track
Centerline._RESULT_BASE = Centerline


@runtime_checkable
class HasCenterline(Protocol):
    """A batched closed centerline: what ``TrackLocalizer`` and
    ``localize.curvature`` / ``speed_profile`` read. ``Track`` and :class:`Centerline`
    satisfy it."""

    center: wp.array      #: ``[E * stride]`` vec3f
    arclen: wp.array      #: ``[E * stride]`` float32
    length: wp.array      #: ``[E]`` float32
    count: wp.array       #: ``[E]`` int32


@runtime_checkable
class HasBand(Protocol):
    """A centerline with its road band: what ``CollisionChecker``, ``PropSampler``,
    ``CheckpointSampler`` and ``HeightFieldBaker`` read. ``Track`` satisfies it."""

    center: wp.array      #: ``[E * stride]`` vec3f
    outer: wp.array       #: ``[E * stride]`` vec3f
    inner: wp.array       #: ``[E * stride]`` vec3f
    count: wp.array       #: ``[E]`` int32
    valid: wp.array       #: ``[E]`` int32


@runtime_checkable
class HasGates(Protocol):
    """Gate positions: what a gates-mode ``Course``'s course line reads.
    ``GateSequence`` satisfies it."""

    position: wp.array    #: ``[E * stride]`` vec3f
    count: wp.array       #: ``[E]`` int32
    valid: wp.array       #: ``[E]`` int32


@runtime_checkable
class HasGateFrames(HasGates, Protocol):
    """Posed gates: what a gates-mode ``Course``'s frame checker and
    ``CheckpointSet.from_gates`` read. ``GateSequence`` satisfies it."""

    forward: wp.array     #: ``[E * stride]`` vec3f
    left: wp.array        #: ``[E * stride]`` vec3f
    right: wp.array       #: ``[E * stride]`` vec3f
    orientation: wp.array  #: ``[E * stride]`` quatf
    half_size: wp.array   #: ``[E * stride]`` float32


@runtime_checkable
class HasGeneration(Protocol):
    """The per-env generation epoch (``[E]`` int32): a ``Track`` / ``GateSequence`` /
    ``Centerline`` whose ``generation`` is set. Per env only, so check it together with
    the protocol that gives the stride: ``check_source(obj, (HasCenterline,
    HasGeneration), consumer=...)``."""

    generation: wp.array  #: ``[E]`` int32


@runtime_checkable
class HasValidity(Protocol):
    """The per-env validity flags (``[E]`` int32, 1 = valid): a ``Track`` /
    ``GateSequence`` / ``Centerline`` / ``CheckpointSet`` whose ``valid`` is set. Per env
    only, so check it together with the protocol that gives the stride:
    ``check_source(obj, (HasCenterline, HasValidity), optional=("valid",), ...)``."""

    valid: wp.array       #: ``[E]`` int32


@runtime_checkable
class HasCheckpoints(Protocol):
    """An ordered per-env checkpoint set: what ``ProgressTracker`` reads.
    ``CheckpointSet`` satisfies it (``CheckpointSampler``'s set, or
    ``CheckpointSet.from_gates`` of a ``GateSequence``)."""

    position: wp.array    #: ``[E * stride]`` vec3f checkpoint centers
    left: wp.array        #: ``[E * stride]`` vec3f crossing-segment endpoints
    right: wp.array       #: ``[E * stride]`` vec3f
    tangent: wp.array     #: ``[E * stride]`` vec3f unit forward directions
    up_half: wp.array     #: ``[E * stride]`` float32 vertical half-openings
    count: wp.array       #: ``[E]`` int32


_MEMBERS: dict = {}


def _protocols(protocol) -> tuple:
    """``protocol`` (one capability protocol, or a tuple of them) as a non-empty tuple of
    protocols; ``TypeError`` for anything else."""
    group = tuple(protocol) if isinstance(protocol, (tuple, list)) else (protocol,)
    if not group:
        raise TypeError("check_source: protocol must be a capability protocol (or a "
                        "tuple of them), got an empty tuple")
    for p in group:
        if not (isinstance(p, type) and getattr(p, "_is_protocol", False)
                and _members_of(p)):
            raise TypeError(f"check_source: protocol must be a capability protocol of "
                            f"track_gen.results (HasCenterline, HasBand, ...) or a tuple "
                            f"of them, got {getattr(p, '__name__', p)!r}")
    return group


def _members_of(protocol) -> "tuple[str, ...]":
    """The annotated members of ``protocol`` (its MRO, base protocols first)."""
    cached = _MEMBERS.get(protocol)
    if cached is not None:
        return cached
    names: list = []
    for klass in reversed(protocol.__mro__):
        if klass in (Protocol, object) or not getattr(klass, "_is_protocol", False):
            continue
        for name in getattr(klass, "__annotations__", {}):
            if name not in names and not name.startswith("_"):
                names.append(name)
    out = tuple(names)
    _MEMBERS[protocol] = out
    return out


def _source_layout(obj, owner: str) -> "Layout | None":
    """``obj.layout`` when it is a :class:`Layout`. TrackGen's own results must hold a
    ``Layout`` or ``None`` (``TypeError`` otherwise); any other object's unrelated
    ``layout`` attribute (a string, an enum of another library) is ignored."""
    if isinstance(obj, (Track, GateSequence, Centerline)):
        return _stored_layout(obj, owner)
    lay = getattr(obj, "layout", None)
    return lay if isinstance(lay, Layout) else None


def _check_and_bind(obj, protocol, *, consumer: str, topology: str = "closed",
                    members: "tuple[str, ...] | None" = None, optional=()):
    """:func:`check_source`, also returning the checked members as read (a
    ``SimpleNamespace``): what a consumer binds at construction, so it never reads (or
    validates) a member twice. An ``optional`` member the source lacks is ``None`` in
    the namespace."""
    if topology not in ("closed", "any"):
        raise ValueError(f"topology must be 'closed' or 'any', got {topology!r}")
    group = _protocols(protocol)
    every: list = []
    for p in group:
        every.extend(n for n in _members_of(p) if n not in every)
    label = " + ".join(p.__name__ for p in group)
    opt = (optional,) if isinstance(optional, str) else tuple(optional)
    bad_opt = [n for n in opt if n not in every]
    if bad_opt:
        raise ValueError(f"check_source: optional members {bad_opt} are not members of "
                         f"{label} ({', '.join(every)})")
    if members is None:
        names = tuple(every)
    else:
        if isinstance(members, str):
            members = (members,)
        names = tuple(members)
        extra = [n for n in names if n not in every]
        if extra or not (names or opt):
            bad = list(extra or names)
            raise ValueError(f"check_source: members {bad} are not members of {label} "
                             f"({', '.join(every)})")
    required = tuple(n for n in names if n not in opt)
    unknown = [n for n in required + opt if n not in _MEMBER_SCHEMA]
    if unknown:
        raise ValueError(f"check_source: {label} has members {unknown} that no TrackGen "
                         f"result schema defines (a protocol member is a field of Track, "
                         f"GateSequence or Centerline)")
    owner = type(obj).__name__
    values = {n: getattr(obj, n, None) for n in required + opt}  # each member read ONCE
    missing = [n for n in required if values[n] is None]
    if missing:
        # Name the protocols and members that are required; the optional ones apart.
        need = [p.__name__ for p in group if any(n not in opt for n in _members_of(p))]
        listed = ", ".join(n for n in every if n not in opt)
        if opt:
            listed += f"; optional: {', '.join(opt)}"
        raise TypeError(f"{consumer} needs a {' + '.join(need) or label} source "
                        f"({listed}): {owner} has no "
                        f"{', '.join(repr(m) for m in missing)}")
    bound = types.SimpleNamespace(**values)
    checked = required + tuple(n for n in opt if values[n] is not None)
    schema = tuple((n, *_MEMBER_SCHEMA[n]) for n in checked)
    try:
        lay = _source_layout(obj, owner)
        if lay is None:
            if not schema:
                raise ValueError(f"{owner} has none of the optional members "
                                 f"{list(opt)} and no layout: nothing gives its shape")
            prefer = next((n for n, per, _ in schema if per == "point"), "center")
            lay = _infer_layout(bound, owner, schema, prefer)
        _check_members(bound, owner, lay, schema, consumer=consumer)
    except ValueError as exc:
        raise ValueError(f"{consumer}: {exc}") from None
    except TypeError as exc:
        raise TypeError(f"{consumer}: {exc}") from None
    if topology == "closed" and not lay.closed:
        raise ValueError(f"{consumer} supports closed loops only (topology='closed'); its "
                         f"source has layout.closed=False")
    return Layout(lay.num_envs, lay.stride, _canonical_device(lay.device), lay.closed), \
        bound


def check_source(obj, protocol, *, consumer: str, topology: str = "closed",
                 members: "tuple[str, ...] | None" = None, optional=()) -> Layout:
    """Check that ``obj`` holds what a consumer reads; return its :class:`Layout`.

    The members of ``protocol`` (or the narrower ``members``) are read with ``getattr``
    (a ``__getattr__`` proxy works; ``obj.validate`` is never called): a missing (or
    ``None``) member raises ``TypeError``. ``protocol`` may be a tuple of protocols
    (``(HasCenterline, HasGeneration)``): their members are checked together, against
    one layout. The layout is ``obj.layout`` when it is a :class:`Layout` (on a
    ``Track`` / ``GateSequence`` / ``Centerline`` it must be one, or ``None``; another
    object's unrelated ``layout`` attribute is ignored), else inferred from the checked
    members only: ``num_envs`` from ``count`` (else the first per-env member),
    ``stride`` from the first per-point member (``1``, i.e. undefined, when the checked
    members are all per env, e.g. ``HasGeneration`` alone), the device of the member
    that gave ``num_envs``, ``closed=True``. Only those members are checked (their
    dtype and per-point / per-env length come from the result schemas: ``center`` is
    ``[E * stride]`` vec3f, ``count`` ``[E]`` int32, ...), as flat 1-D arrays on the
    layout's device, contiguous; fields outside them are never looked at. Host only.

    Args:
        obj: The source (a ``Track``, ``GateSequence``, ``Centerline``, or any object
            with the members).
        protocol: The capability protocol (``HasCenterline``, ``HasBand``, ...), or a
            tuple of them.
        consumer: The consumer's name, prefixed to every message
            (``"CollisionChecker"``).
        topology: The consumer's topology: ``"closed"`` refuses a source whose layout
            has ``closed=False``; ``"any"`` accepts both.
        members: The members the consumer reads when it is a subset of the protocol's.
        optional: Members of ``protocol`` read only when present: each
            one the source has (not ``None``) is checked like a required member (same
            messages), a missing one is skipped (``valid`` / ``generation``: a consumer
            then falls back to "every env valid" / "no self-reset").

    Returns:
        The source's :class:`Layout` (canonical device).

    Raises:
        TypeError: ``protocol`` is not a capability protocol (or a tuple of them); a
            missing member (naming the protocol, its members and the missing ones); a
            TrackGen result whose ``layout`` is neither a ``Layout`` nor ``None``.
        ValueError: ``members`` (or ``optional``) that are not members of ``protocol``;
            a member that
            does not match (``CollisionChecker: Track.inner: expected a contiguous
            [3072] vec3f ([E*stride] = [8*384]) array on cpu, got shape (3064,) vec3f on
            cpu``); a ``closed=False`` source for a closed-only consumer.
    """
    return _check_and_bind(obj, protocol, consumer=consumer, topology=topology,
                           members=members, optional=optional)[0]
