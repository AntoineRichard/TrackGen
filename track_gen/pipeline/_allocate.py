"""Channel buffer planning, carried attribute families, and ``out=`` overlap tracking."""
from __future__ import annotations

import dataclasses
import gc
import numbers
import types
import weakref

import warp as wp

from ._validate import PlanError, _PROLOGUE, _decl, _is_seed_form, _label

# ---------------------------------------------------------------------------------------
# The plan (allocation)
# ---------------------------------------------------------------------------------------

class _Plan:
    """Channel versions, exports, plugin channels and fail bits, shared by every
    stage's builder."""

    def __init__(self, layout, raw: int, device, writers, bound, *, n_max=None,
                 max_gates=None, anchors: int = 0) -> None:
        self.layout = layout
        self.raw = int(raw)
        self.device = device
        self.n_max = int(layout.stride if n_max is None else n_max)
        self.max_gates = None if max_gates is None else int(max_gates)
        self.anchors = int(anchors)
        self.final = {ch: ids[-1] for ch, ids in writers.items()}
        self.bound = dict(bound)              # exported channel -> result array
        # Roadmap PR13b: out.attributes, bound lazily (at the final write of their
        # result-domain channel, iff the family is exported).
        self.bound_attrs: dict = {}           # result-domain channel -> caller array
        self.bound_used: set = set()          # the result-domain channels bound
        self.current: dict = {}               # channel -> latest version
        self.versions: dict = {}              # channel -> [(index, stage_id, array)]
        self.plugin_channels: dict = {}       # plugin channel -> (dtype, per)
        self.private_channels: dict = {}      # built-in private channel -> (dtype, per)
        self.fail_bits: dict = {}             # bit name -> bit index (assignment order)
        self.fail_owner: dict = {}            # bit name -> stage id
        self.bits_of: dict = {}               # stage id -> [bit names]
        # Roadmap PR13a: the carried families (key -> _Family, fixed by the first
        # writer), the constant versions (id(array) -> value) and the cl resamplers'
        # slot indices (the stale-read rule).
        self.families: dict = {}
        self.constants: dict = {}
        self.images: set = set()
        self.resamplers: tuple = ()
        self.slot_ids: list = []              # slot index -> stage id
        self.index_of: dict = {}              # id(array) -> the writer's slot index

    def length(self, per: str) -> int:
        E = int(self.layout.num_envs)
        if per == "env":
            return E
        if per == "raw":
            return E * self.raw
        if per == "cl":
            return E * self.n_max
        if per == "anchors" and self.anchors > 0:
            return E * self.anchors
        if per == "gates" and self.max_gates is not None:
            return E * self.max_gates
        if per in ("anchors", "gates"):
            raise ValueError(f"per={per!r}: this pipeline has no {per} domain")
        raise ValueError(f"unknown per={per!r}; expected 'env', 'raw', 'cl', 'anchors' "
                         f"or 'gates'")

    def add(self, channel: str, index: int, stage_id: str, arr) -> None:
        self.current[channel] = arr
        self.versions.setdefault(channel, []).append((index, stage_id, arr))
        self.index_of[id(arr)] = index

    def declare_constant(self, arr, value: float) -> None:
        self.constants[id(arr)] = float(value)

    def constant_of(self, arr) -> "float | None":
        return self.constants.get(id(arr))

    def record_family(self, channel: str, dtype, interp, export, writer: str) -> None:
        """The first writer of a family channel fixes its dtype / interp / export."""
        from ..stages.channels import family_key  # noqa: PLC0415

        key = family_key(channel)
        if key not in self.families:
            self.families[key] = _Family(key, channel, dtype, interp, export, writer)

    def for_stage(self, slot: _Slot) -> "_StagePlan":
        return _StagePlan(self, slot)

    # -- fail bits ------------------------------------------------------------------
    def _claim(self, slot: _Slot, name: str, bit: int) -> None:
        if name in self.fail_owner:
            raise PlanError(f"{_label(slot.ref)}: fail bit name {name!r} is already taken "
                            f"by stage {self.fail_owner[name]!r}")
        self.fail_bits[name] = bit
        self.fail_owner[name] = slot.id
        self.bits_of.setdefault(slot.id, []).append(name)

    def fail_bit(self, slot: _Slot, name: str) -> int:
        from ..stages.channels import PLUGIN_FAIL_BITS  # noqa: PLC0415

        taken = {b for b in self.fail_bits.values() if b in PLUGIN_FAIL_BITS}
        free = [b for b in PLUGIN_FAIL_BITS if b not in taken]
        if not free:
            names = [n for n, b in self.fail_bits.items() if b in PLUGIN_FAIL_BITS]
            raise PlanError(f"{_label(slot.ref)}: no plugin fail bit left: bits 16-30 are "
                            f"taken by {names}; a pipeline holds at most "
                            f"{len(PLUGIN_FAIL_BITS)} plugin fail bits")
        self._claim(slot, name, free[0])
        return free[0]

    def reserve_fail_bits(self, slot: _Slot, cls, table) -> None:
        if not slot.builtin:
            raise PlanError(f"{_label(slot.ref)}: bits 0-15 are reserved for TrackGen's "
                            f"built-in checks; a plugin check takes its bit from "
                            f"b.fail_bit()")
        for name, bit in table.items():
            if not 0 <= int(bit) < 16:
                raise PlanError(f"{_label(slot.ref)}: built-in fail bit {name!r}={bit} is "
                                f"outside 0-15")
            self._claim(slot, str(name), int(bit))


@dataclasses.dataclass(frozen=True)
class _Family:
    """A carried (or exported) attribute: its dtype, interp and export key, fixed by its
    first writer and shared by every image."""

    key: str
    origin: str                 # the first writer's channel (raw.acme.grip, cl.z, ...)
    dtype: object
    interp: "str | None"
    export: "str | None"        # the result key, or None
    writer: str                 # the first writer's stage id


@dataclasses.dataclass(frozen=True)
class _Carry:
    """One family a carrier carries (``StageBuilder._carried()``)."""

    src_port: str
    dst_port: str
    src: str
    dst: str
    key: str
    dtype: object
    interp: "str | None"
    constant: "float | None"    # the source version's constant value


class _StagePlan:
    """What a stage's :class:`~track_gen.plugin.StageBuilder` sees of the plan."""

    def __init__(self, plan: _Plan, slot: _Slot) -> None:
        self._plan = plan
        self._slot = slot
        self.reads = types.MappingProxyType(dict(slot.reads))
        self.writes = types.MappingProxyType(dict(slot.writes))
        decl_reads, decl_writes = _decl(slot)
        self._declared = {**decl_reads, **decl_writes}
        # The versions written by EARLIER stages (a channel this stage rewrites keeps
        # reading the version before its own).
        self._visible = {ch: plan.current[ch] for ch in slot.reads.values()}

    def channel(self, name: str):
        """``(dtype, per)`` of a catalogue channel or of a plugin channel already
        written; ``None`` for a plugin channel nobody wrote yet."""
        from ..stages import CHANNELS  # noqa: PLC0415

        c = CHANNELS.get(name)
        if c is not None:
            return c.dtype, c.per
        priv = self._plan.private_channels.get(name)
        if priv is not None:
            return priv
        return self._plan.plugin_channels.get(name)

    def declared_channel(self, port: str) -> "str | None":
        """The channel the stage class declares for ``port`` (before any rewiring)."""
        return self._declared.get(port)

    def length(self, per: str) -> int:
        return self._plan.length(per)

    def define(self, name: str, dtype, per: str) -> None:
        """Fix a plugin channel's dtype and size (its first writer)."""
        self._plan.plugin_channels[name] = (dtype, per)

    def is_first_write(self, channel: str) -> bool:
        """Whether no earlier stage wrote ``channel`` (its first writer fixes its dtype,
        interp and export)."""
        return channel not in self._plan.current

    def read(self, port: str):
        ch = self.reads[port]
        arr = self._visible[ch]
        self._check_stale(ch, arr)
        return arr

    def _check_stale(self, ch: str, arr) -> None:
        """The stale-read rule: a ``per="cl"`` plugin channel a STAGE wrote (not a
        carried image) before a cl resampler that lies between its writer and this
        reader sits on the pre-resample points."""
        plan, slot = self._plan, self._slot
        from ..stages.channels import is_plugin_channel  # noqa: PLC0415

        if not (is_plugin_channel(ch) and ch.startswith("cl.")) or ch in plan.images:
            return
        info = plan.plugin_channels.get(ch)
        if info is None or info[1] != "cl":
            return
        w = plan.index_of.get(id(arr))
        if w is None:
            return
        between = [u for u in plan.resamplers if w < u < slot.index]
        if between:
            writer = next(sid for idx, sid, a in plan.versions[ch] if a is arr)
            res = plan.slot_ids[between[0]]
            raise PlanError(
                f"stage {slot.id!r} reads {ch}, written by {writer!r} before the uniform "
                f"resample ({res!r}), which does not carry stage-written channels (the "
                f"values sit on the pre-uniform points): write it after {res!r}, or "
                f"carry it from the generator (raw.{ch[3:]})")

    def _exports(self, ch: str, port: str, export) -> bool:
        """Whether the family of result-domain channel ``ch`` is exported, as fixed at
        this (final) write: by its first writer earlier in the pipeline (a carried image
        or a rewrite), or by this very write (``export``)."""
        from ..stages.channels import family_key  # noqa: PLC0415

        fam = self._plan.families.get(family_key(ch))
        if fam is not None:
            return fam.export is not None
        return not port.startswith("~") and export is not None

    def write(self, port: str, *, interp=None, export=None, fill=None):
        plan, slot = self._plan, self._slot
        ch = self.writes[port]
        dtype, per = self.channel(ch)
        bound = plan.bound.get(ch)
        if bound is None and ch in plan.bound_attrs and plan.final.get(ch) == slot.id \
                and self._exports(ch, port, export):
            bound = plan.bound_attrs[ch]
            plan.bound_used.add(ch)
        if bound is not None and plan.final.get(ch) == slot.id:
            if bound.dtype is not dtype:
                got = getattr(bound.dtype, "__name__", bound.dtype)
                want = getattr(dtype, "__name__", dtype)
                if ch in plan.bound_attrs:
                    key = ch.split(".", 1)[1]
                    raise ValueError(f"out.attributes[{key!r}] is {got}; this pipeline "
                                     f"exports {key!r} as {want}")
                raise ValueError(f"out=: the array bound to {ch} has dtype {got}; the "
                                 f"channel is {want}")
            arr = bound
        elif fill is not None:
            arr = wp.full(plan.length(per), fill, dtype=dtype, device=plan.device)
        else:
            arr = wp.zeros(plan.length(per), dtype=dtype, device=plan.device)
        first = ch not in plan.current
        plan.add(ch, slot.index, slot.id, arr)
        from ..stages.channels import CHANNELS, channel_domain  # noqa: PLC0415

        if port.startswith("~"):
            # A carried image: the family of its source; a constant source stays one.
            plan.images.add(ch)
            src = next(src for src, dst in slot.carries if dst == ch)
            value = plan.constant_of(self._visible.get(src))
            if value is not None:
                plan.declare_constant(arr, value)
        elif first and channel_domain(ch) is not None and per != "env" and (
                ch not in CHANNELS or ch in ("raw.z", "raw.half_width")):
            interp = interp if interp is not None else (
                CHANNELS[ch].interp if ch in CHANNELS else None)
            plan.record_family(ch, dtype, interp, export, slot.id)
        return arr

    def declare_constant(self, arr, value: float) -> None:
        self._plan.declare_constant(arr, value)

    def constant_of(self, arr) -> "float | None":
        return self._plan.constant_of(arr)

    def carried(self) -> list:
        """The families this carrier carries, in order (``_Carry``)."""
        from ..stages.channels import CHANNELS, family_key  # noqa: PLC0415

        plan = self._plan
        out = []
        for src, dst in self._slot.carries:
            key = family_key(src)
            fam = plan.families.get(key)
            if src in CHANNELS:
                dtype, interp = CHANNELS[src].dtype, CHANNELS[src].interp
            elif fam is not None:
                dtype, interp = fam.dtype, fam.interp
            else:
                dtype, interp = plan.plugin_channels[src][0], None
            out.append(_Carry("~" + src, "~" + dst, src, dst, key, dtype, interp,
                              plan.constant_of(self._visible[src])))
        return out

    def fail_bit(self, name: str) -> int:
        return self._plan.fail_bit(self._slot, name)

    def reserve_fail_bits(self, cls, table) -> None:
        self._plan.reserve_fail_bits(self._slot, cls, table)


def _result_attributes(plan: _Plan, kind) -> "tuple[dict, dict]":
    """``(key -> final array, key -> AttributeInfo)`` of every exported family whose
    result-domain image exists (``cl.<key>`` for a Track, ``gates.<key>`` for a
    GateSequence: best effort, an attribute with no path to the gates is left out). An
    exported channel a STAGE wrote before a cl resampler is refused (the commit's read
    follows the stale-read rule)."""
    from .program import AttributeInfo  # noqa: PLC0415

    attrs, infos = {}, {}
    for key, fam in plan.families.items():
        if fam.export is None:
            continue
        ch = f"{kind.domain}.{key}"
        arr = plan.current.get(ch)
        if arr is None:
            continue
        if kind.domain == "cl" and ch not in plan.images:
            w = plan.index_of.get(id(arr), -1)
            later = [u for u in plan.resamplers if u > w]
            if later:
                writer = plan.versions[ch][-1][1]
                raise PlanError(
                    f"{ch} is exported, but stage {writer!r} writes it before the uniform "
                    f"resample ({plan.slot_ids[later[0]]!r}), which does not carry "
                    f"stage-written channels: write it after "
                    f"{plan.slot_ids[later[0]]!r}, or carry it from the generator "
                    f"(raw.{key})")
        pad = -1 if fam.dtype is wp.int32 else float("nan")
        attrs[key] = arr
        infos[key] = AttributeInfo(key=key, channel=ch, dtype=fam.dtype,
                                   interp=fam.interp, padding=pad, domain=kind.domain)
    return attrs, infos


def _offset_seeds(seeds, out):
    """``seeds`` for a Program writing ``out``: ``None`` / an int on a VIEW (``out`` is
    ``big.view(e0, e1)``) seed env ``e`` of the view with ``base + e0 + e`` (``base``: the
    int, or 0), so a mixed batch with default seeds is seeded like one batch; every other
    form is bound as given."""
    offset = int(getattr(out, "_env_offset", 0) or 0) if out is not None else 0
    if offset and (seeds is None or (isinstance(seeds, numbers.Integral)
                                     and not isinstance(seeds, bool))):
        return (0 if seeds is None else int(seeds)) + offset
    return seeds


def _seed_state(seeds, E: int, dev, stream):
    """The Program's ``SeedState``: built from a seed form, or ``seeds`` itself (checked
    against the batch). ``build`` admits only those (:func:`_check_seeds`);
    ``TrackGenerator`` passes the SeedState it built (a test stand-in passes through)."""
    from ..seeds import SeedState  # noqa: PLC0415

    if _is_seed_form(seeds):
        return SeedState(E, dev, seeds, default_stream=stream)
    if isinstance(seeds, SeedState):
        if seeds.num_envs != E or str(wp.get_device(seeds.device)) != str(dev):
            raise ValueError(f"seeds: a SeedState for {seeds.num_envs} envs on "
                             f"{seeds.device!r}; the batch is {E} envs on {dev}")
    return seeds


# ---------------------------------------------------------------------------------------
# The out= overlap registry (roadmap PR13b): the result storage of every live Program,
# keyed by the root allocation of its ``count`` array (weak: no state outlives arrays).
# ---------------------------------------------------------------------------------------

_LIVE_RESULTS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _root_of(arr):
    """The allocation ``arr`` is a view of (``arr`` itself when it owns its memory)."""
    root = arr
    while isinstance(getattr(root, "_ref", None), wp.array):
        root = root._ref
    return root


def _env_span(result) -> "tuple[object, int, int]":
    """``(root, lo, hi)``: the env range of ``result.count`` in its root allocation."""
    count = result.count
    root = _root_of(count)
    item = int(wp.types.type_size_in_bytes(count.dtype))
    lo = (int(count.ptr or 0) - int(root.ptr or 0)) // item
    return root, lo, lo + int(count.shape[0])


def _is_partial(result) -> bool:
    """Whether ``result`` covers only part of the allocation its ``count`` lives in (a
    view of a larger result: a mixed batch's share)."""
    root, lo, hi = _env_span(result)
    return lo != 0 or hi != int(root.shape[0])


def _live_overlaps(root, lo: int, hi: int) -> list:
    return [(a, b) for a, b, ref in _LIVE_RESULTS.get(root, ())
            if ref() is not None and a < hi and lo < b]


def _check_overlap(out) -> None:
    """``out=`` must not overlap the result of a live Program (host only)."""
    root, lo, hi = _env_span(out)
    hits = _live_overlaps(root, lo, hi)
    if hits:
        gc.collect()              # a discarded Program kept alive by a reference cycle
        hits = _live_overlaps(root, lo, hi)
    if hits:
        a, b = hits[0]
        raise PlanError(f"out: envs [{lo}, {hi}) of this storage are already written by a "
                        f"live Program (envs [{a}, {b}) of the same allocation); views "
                        f"given to different generators must be disjoint; to rebuild "
                        f"into the same storage, release the earlier generator / Program "
                        f"first (del gen)")


def _register_result(program, result) -> None:
    """Record ``program``'s result storage once the Program is usable (after its
    warm-up: a build that raises never blocks a retry with the same ``out=``)."""
    if not isinstance(getattr(result, "count", None), wp.array):
        return                    # a test stand-in result (no storage to protect)
    root, lo, hi = _env_span(result)
    entries = [e for e in _LIVE_RESULTS.get(root, ()) if e[2]() is not None]
    entries.append((lo, hi, weakref.ref(program)))
    _LIVE_RESULTS[root] = entries



def _pad_value(dtype):
    """An attribute's padding: NaN (every component), ``-1`` for int32."""
    nan = float("nan")
    if dtype is wp.int32:
        return -1
    if dtype is wp.vec2f:
        return wp.vec2f(nan, nan)
    if dtype is wp.vec3f:
        return wp.vec3f(nan, nan, nan)
    return nan


