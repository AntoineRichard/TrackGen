"""Host-side pipeline spec validation, stage resolution, and channel planning."""
from __future__ import annotations

import dataclasses
import math
import numbers
import types
import warnings
from collections.abc import Mapping as _MappingABC

import warp as wp

from .spec import BatchSpec, PipelineSpec, StageRef

_GENERATOR = "generator"
_GATE_GENERATOR = "gate_generator"
_GENERATOR_KINDS = (_GENERATOR, _GATE_GENERATOR)
_PROLOGUE = "<prologue>"
_TRACK_DTYPES = {"vec3f": wp.vec3f, "float32": wp.float32, "int32": wp.int32,
                 "quatf": wp.quatf}
_ON_INVALID = ("keep", "poison")
# Params fields baked as host scalars by several stages: one value per pipeline.
_AGREE = {
    "half_width": "the stages with a half_width field share one value: the nominal width "
                  "(the per-point width is cl.half_width)",
    "gate_radius": "one value per pipeline: gate_relax.spheres separates the gates to "
                   "the distance validity.gate_default checks",
}


class PlanError(ValueError):
    """A pipeline spec the planner refuses; raised before anything is allocated, except
    for the build-time rules checked right after a stage's ``build`` (its declared write
    ports, its fail bits, a plugin channel's dtype)."""


# ---------------------------------------------------------------------------------------
# Host-side checks
# ---------------------------------------------------------------------------------------

def _is_int(v) -> bool:
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _check_spec_shape(spec) -> None:
    """The batch, the ids and the generator slot (no registry, no allocation)."""
    if not isinstance(spec, PipelineSpec):
        raise TypeError(f"build() expects a PipelineSpec, got {type(spec).__name__}")
    batch: BatchSpec = spec.batch
    if not _is_int(batch.num_envs) or batch.num_envs < 1:
        raise PlanError(f"BatchSpec.num_envs must be an int >= 1, got {batch.num_envs!r}")
    if not _is_int(batch.n_max) or batch.n_max < 3:
        raise PlanError(f"BatchSpec.n_max must be an int >= 3, got {batch.n_max!r}")
    gate = batch.max_gates is not None
    if gate and (not _is_int(batch.max_gates) or batch.max_gates < 2):
        raise PlanError(f"BatchSpec.max_gates must be None (a track pipeline) or an int "
                        f">= 2, got {batch.max_gates!r}")
    if type(batch.closed) is not bool:
        raise PlanError(f"BatchSpec.closed must be a bool, got {batch.closed!r}")
    if batch.on_invalid not in _ON_INVALID:
        raise PlanError(f"BatchSpec.on_invalid must be 'keep' or 'poison', got "
                        f"{batch.on_invalid!r}")
    if not spec.stages:
        raise PlanError("the pipeline has no stages; the first must be the generator")
    ids = spec.ids
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise PlanError(f"duplicate stage ids {dup}; give one of them an explicit "
                        f"StageRef(id=...)")
    gi = spec._generator_index()
    if gi == len(spec.stages):
        raise PlanError("the pipeline has no generator: every stage is a randomizer; the "
                        "first stage after them must be the generator")
    for ref in spec.stages[:gi]:
        target = _ref_param(ref, "stage")
        if target != _GENERATOR:
            where = f"right before stage {target!r}: spec.insert_before({target!r}, ...)" \
                if isinstance(target, str) and target else "right before its target stage"
            raise PlanError(f"{_label(ref)} is listed before the generator: only the "
                            f"generator's randomizers (stage='generator') may precede it; "
                            f"list it {where}")
    first = spec.stages[gi]
    if gate:
        if first.kind not in _GENERATOR_KINDS:
            raise PlanError(f"the first stage of a gate pipeline must be the generator "
                            f"(kind='gate_generator', or kind='generator' with a stations "
                            f"stage), got {first.kind!r}")
    else:
        for ref in spec.stages:
            if ref.kind == _GATE_GENERATOR:
                raise PlanError(f"{_label(ref)}: a gate generator needs a gate pipeline "
                                f"(BatchSpec.max_gates)")
        if first.kind != _GENERATOR:
            raise PlanError(f"the first stage must be the generator (kind='generator'), "
                            f"got {first.kind!r}")
    gens = [ref.slot_id for ref in spec.stages if ref.kind in _GENERATOR_KINDS]
    if len(gens) != 1:
        raise PlanError(f"exactly one generator stage, got {len(gens)}: {gens}")
    if first.slot_id != _GENERATOR:
        raise PlanError(f"the generator stage's id must be 'generator', got "
                        f"{first.slot_id!r}")
    # capacity: the centerline generator's raw default only (Stage.capacity() overrides
    # it).
    for ref in spec.stages:
        allowed = ("raw",) if ref.kind == _GENERATOR else ()
        bad = sorted(k for k in ref.capacity if k not in allowed)
        if bad:
            raise PlanError(
                f"{_label(ref)}: unknown capacity keys {bad}; only the generator takes "
                f"capacity, and only 'raw' (the default raw point count)")


def _ref_param(ref: StageRef, field: str):
    """``field`` of a StageRef's params (a mapping or a Params instance), or ``None``."""
    p = ref.params
    if isinstance(p, _MappingABC):
        return p.get(field)
    return getattr(p, field, None) if p is not None else None


def _stage_class(ref: StageRef, registry):
    """The class (or legacy spec) of ``ref`` (host only), or ``None`` when it cannot be
    looked up (an unknown name: ``_resolve`` reports it)."""
    from .. import stages as _stages  # noqa: PLC0415

    try:
        if ref.kind in _GENERATOR_KINDS or ref.kind in _stages.OPEN_KINDS:
            return registry.get(ref.kind, ref.name)
        return _stages.get(ref.kind, ref.name)
    except Exception:  # noqa: BLE001 - unknown / quarantined: reported by _resolve
        return None


def _check_topology(spec: PipelineSpec, registry=None) -> None:
    """``BatchSpec.closed=False`` is refused in 0.x, right after the spec-shape check:
    before the generator is bound and before any ``Params.validate`` (the stage CLASSES
    only), naming the stages that support closed loops only (``Stage.topology``; a legacy
    generator spec counts as ``"closed"``)."""
    if spec.batch.closed is not False:
        return
    from ..plugin import registry as _default_registry  # noqa: PLC0415

    reg = _default_registry if registry is None else registry
    closed = []
    for ref in spec.stages:
        cls = _stage_class(ref, reg)
        if cls is None:
            continue
        if getattr(cls, "topology", "closed") != "any":
            what = ref.name if ref.kind in _GENERATOR_KINDS else f"{ref.kind}.{ref.name}"
            closed.append(f"{ref.slot_id!r} ({what})")
    if closed:
        raise PlanError(f"BatchSpec.closed=False: open tracks are not supported in 0.x: "
                        f"stages {', '.join(closed)} support closed loops only "
                        f"(Stage.topology='closed'); open topology arrives after 1.0")
    raise PlanError("BatchSpec.closed=False: open tracks are not supported in 0.x (every "
                    "stage declares topology='any', but the results, the commit and the "
                    "utilities assume closed loops); open topology arrives after 1.0")


def _is_seed_form(seeds) -> bool:
    """Whether ``seeds`` is a form ``SeedState`` builds from (``None``, an int, a
    ``wp.array``, a ``PerEnvSeededRNG`` or anything with ``seeds_warp``)."""
    from .._src.rng_utils import PerEnvSeededRNG  # noqa: PLC0415

    return seeds is None or isinstance(seeds, (numbers.Integral, wp.array, PerEnvSeededRNG)) \
        or hasattr(seeds, "seeds_warp")


def _check_seeds(seeds) -> None:
    """``build(seeds=...)``: a ``SeedState`` or a form it builds from (host-only)."""
    from ..seeds import SeedState  # noqa: PLC0415

    if not (_is_seed_form(seeds) or isinstance(seeds, SeedState)):
        raise TypeError(f"seeds must be None, an int, an [E] int32 wp.array, a "
                        f"PerEnvSeededRNG or a SeedState; got {type(seeds).__name__}")


def _label(ref: StageRef) -> str:
    return f"stage {ref.slot_id!r} ({ref.kind}.{ref.name})"


@dataclasses.dataclass
class _Slot:
    """One resolved stage of the plan."""

    index: int
    id: str
    ref: StageRef
    cls: object                 # the Stage class (or the generator slot's class)
    instance: object
    params: object              # the resolved Params (generator: binding.params)
    reads: dict                 # port -> channel (after the ports)
    writes: dict
    builtin: bool = True        # shipped with track_gen (the registry's own record)
    ports: dict = dataclasses.field(default_factory=dict)   # effective rewiring
    layout: object = None       # the stage's Layout (its point domain)
    generator: "str | None" = None  # "centerline" | "anchors" | None
    capacity: "dict | None" = None  # an anchors producer's {"gates": A, "min_gates": k}
    carries: tuple = ()             # the (src, dst) channels a carrier carries
    centerline: bool = False        # a gate Program's stage before the anchors producer


def _decl(s) -> "tuple[dict, dict]":
    """The declared ``(reads, writes)`` of a slot: its instance's (the generator slot's
    writes include the generator's raw attributes), else its class's."""
    src = s.instance if s.instance is not None else s.cls
    return dict(getattr(src, "reads", {})), dict(getattr(src, "writes", {}))


def _effective_ports(cls, ref: StageRef, gate: bool) -> dict:
    """``StageRef.ports``, plus, for an ``elevation`` stage of a gate Program that runs
    on the gates (after the anchors producer), the default gate rewiring of its ``cl.*``
    ports (explicit ports override it): the catalogue pairs of
    ``ELEVATION_GATE_CHANNELS``, and plugin channels by prefix (``cl.<pkg>.<name>`` ->
    ``gates.<pkg>.<name>``)."""
    from ..stages.channels import ELEVATION_GATE_CHANNELS, is_plugin_channel  # noqa

    ports = {}
    if gate and ref.kind == "elevation":
        for p, ch in {**dict(cls.reads), **dict(cls.writes)}.items():
            if ch in ELEVATION_GATE_CHANNELS:
                ports[p] = ELEVATION_GATE_CHANNELS[ch]
            elif is_plugin_channel(ch) and ch.startswith("cl."):
                ports[p] = "gates." + ch[3:]
    ports.update(ref.ports)
    return ports


def _domain_layout(slot_cls, ref: StageRef, ports: dict, *, gate: bool, batch,
                   generator: "str | None", centerline: bool = False):
    """The stage's :class:`Layout` from its (rewired) ports, before any validation:
    ``N_max`` on a track and for the centerline stages of a gate Program, ``max_gates``
    for every gate stage. ``centerline``: a gate Program's stage before the anchors
    producer (a ``relaxed_stations`` sub-pipeline stage, e.g. an elevation on the
    relaxed centerline: its ``cl.*`` ports stay)."""
    from ..plugin.stage import Layout  # noqa: PLC0415
    from ..stages.channels import (CHANNELS, channel_domain, is_gate_channel,  # noqa
                                   is_plugin_channel)

    E, dev = int(batch.num_envs), str(wp.get_device(batch.device))
    n_max = int(batch.n_max)
    closed = bool(batch.closed)
    if generator in ("centerline",):
        return Layout(E, n_max, dev, closed)
    if generator == "anchors":
        return Layout(E, int(batch.max_gates), dev, closed)
    declared = {**dict(slot_cls.reads), **dict(slot_cls.writes)}
    chans = {p: ports.get(p, ch) for p, ch in declared.items()}
    label = _label(ref)
    gate_chans = [ch for ch in chans.values() if is_gate_channel(ch) or (
        is_plugin_channel(ch) and channel_domain(ch) in ("anchors", "gates"))]
    if not gate:
        if gate_chans:
            raise PlanError(f"{label}: channel {gate_chans[0]!r} belongs to the gate "
                            f"pipeline (BatchSpec.max_gates); a track pipeline has none")
        return Layout(E, n_max, dev, closed)
    cl_plugin = [ch for ch in chans.values()
                 if is_plugin_channel(ch) and channel_domain(ch) == "cl"]
    cl_cat = [ch for ch in chans.values() if ch in CHANNELS and ch.startswith("cl.")]
    on_gates = [ch for ch in gate_chans if ch.startswith("gates.")]
    gates_plugin = [ch for ch in on_gates if is_plugin_channel(ch)]
    if cl_plugin and on_gates:
        raise PlanError(f"{label}: plugin channel {cl_plugin[0]!r} is a centerline "
                        f"channel; a gate-domain stage reads and writes "
                        f"gates.<pkg>.<name>")
    if gates_plugin and cl_cat:
        raise PlanError(f"{label}: plugin channel {gates_plugin[0]!r} is a gate channel; "
                        f"a centerline stage reads and writes cl.<pkg>.<name>")
    if ref.kind == "elevation" and not centerline:
        for p, ch in chans.items():
            if ch in CHANNELS and ch.startswith("cl."):
                raise PlanError(f"{label}: port {p!r} reads {ch!r}, which has no gate "
                                f"counterpart (the default gate rewiring covers cl.xy, "
                                f"cl.count, cl.arclen2, cl.length2 and cl.z); wire it "
                                f"with StageRef(ports=...)")
    if cl_cat and on_gates:
        raise PlanError(f"{label} has centerline (cl.*) and gate (gates.*) ports after "
                        f"rewiring; a stage runs on one point domain")
    stride = n_max if (cl_cat or cl_plugin) else int(batch.max_gates)
    return Layout(E, stride, dev, closed)


def _check_capacity(cls, cap) -> dict:
    """An anchors producer's ``capacity()``: ``{"gates": A >= 1, "min_gates": 0..A}``."""
    name = cls.__name__
    if not isinstance(cap, dict):
        try:
            cap = dict(cap or {})
        except TypeError:
            raise ValueError(f"{name}.capacity() must return a mapping, got {cap!r}") \
                from None
    unknown = sorted(str(k) for k in cap if k not in ("gates", "min_gates"))
    if unknown:
        raise ValueError(f"{name}.capacity() returned unknown keys {unknown}; an anchors "
                         f"stage accepts ['gates', 'min_gates']")
    A = cap.get("gates")
    if not _is_int(A) or A < 1:
        raise ValueError(f"{name}.capacity()['gates'] must be an int >= 1 (the anchor "
                         f"rows per env), got {A!r}")
    k = cap.get("min_gates", 0)
    if not _is_int(k) or not 0 <= k <= A:
        raise ValueError(f"{name}.capacity()['min_gates'] must be an int in [0, "
                         f"{int(A)}], got {k!r}")
    return {"gates": int(A), "min_gates": int(k)}


def _resolve(spec: PipelineSpec, binding, layout, registry=None) -> "list[_Slot]":
    from .. import stages as _stages  # noqa: PLC0415
    from ..plugin import registry as _default_registry  # noqa: PLC0415
    from ..plugin.params import _check_values, _coerce, _static_view  # noqa: PLC0415
    from ..plugin.stage import _is_stage  # noqa: PLC0415
    from ..stages.track import ElevationFlat, OffsetDefault, ValidityDefault, Xpbd  # noqa: PLC0415
    from ._binding import _GeneratorSlot

    reg = _default_registry if registry is None else registry
    batch = spec.batch
    gate = batch.max_gates is not None
    slots = []
    # A gate Program: whether the anchors producer (a gate generator or a stations stage)
    # ran: an elevation after it runs on the gates (rewired), one before it on the
    # relaxed centerline.
    anchored = False
    for i, ref in enumerate(spec.stages):
        sid = ref.slot_id
        if ref.kind in _GENERATOR_KINDS:
            if binding.name != ref.name:
                raise PlanError(f"{_label(ref)}: the bound generator is "
                                f"{binding.name!r}")
            if binding.kind != ref.kind:
                raise PlanError(f"{_label(ref)}: the bound generator is a "
                                f"{binding.kind.replace('_', ' ')}")
            if ref.kind == _GENERATOR:
                kind, cls, inst = "centerline", _GeneratorSlot, _GeneratorSlot(binding)
            else:
                kind, cls, inst = "anchors", binding.spec, None
            slot_layout = _domain_layout(cls, ref, {}, gate=gate, batch=batch,
                                         generator=kind)
            bl = binding.layout
            if (bl.num_envs, bl.stride, bl.device) != \
                    (slot_layout.num_envs, slot_layout.stride, slot_layout.device):
                raise PlanError(f"{_label(ref)}: the generator was bound for {bl}, the "
                                f"batch is {slot_layout}")
            slot = _Slot(i, sid, ref, cls, inst, binding.params, {}, {}, layout=slot_layout,
                         generator=kind)
            if kind == "centerline":
                try:
                    slot.builtin = bool(reg.describe(_GENERATOR, ref.name).builtin)
                except ValueError:
                    slot.builtin = False
            if kind == "anchors":
                slot.builtin = bool(reg.describe(_GATE_GENERATOR, ref.name).builtin)
                slot.capacity = _check_capacity(cls, cls().capacity(
                    _static_view(binding.params), slot_layout))
            anchored = kind == "anchors"
            slots.append(slot)
            continue
        builtin = True
        if ref.kind in _stages.OPEN_KINDS:
            try:
                cls = reg.get(ref.kind, ref.name)
            except ValueError as exc:            # unknown name (PluginLoadError passes)
                raise PlanError(f"{_label(ref)}: {exc}") from None
            builtin = bool(reg.describe(ref.kind, ref.name).builtin)
        else:
            cls = _stages.get(ref.kind, ref.name)
        if cls is None:
            track_kinds = sorted(_stages.TRACK_KINDS)
            gate_kinds = sorted({_GATE_GENERATOR, *(
                k for k in (*_stages.available(), *_stages.OPEN_KINDS)
                if k not in _stages.TRACK_KINDS and k != _GENERATOR)})
            if ref.kind not in {*_stages.available(), *_stages.OPEN_KINDS}:
                raise PlanError(f"{_label(ref)}: unknown stage kind {ref.kind!r}; kinds: "
                                f"{['generator', *track_kinds]}; gate pipeline kinds: "
                                f"{gate_kinds}")
            raise PlanError(
                f"{_label(ref)}: unknown {ref.kind} stage {ref.name!r}; built-in "
                f"{ref.kind} stages: {_stages.available(ref.kind)} (kind {ref.kind!r} is "
                f"not open to plugins)")
        # A gate Program's stage before a later anchors producer (a stations stage)
        # runs on the centerline; without any anchors producer every stage is a gate
        # one (the PR11 rewiring, and its hints).
        centerline = gate and not anchored and any(
            r.kind == "stations" for r in spec.stages[i + 1:])
        ports = _effective_ports(cls, ref, gate and not centerline)
        slot_layout = _domain_layout(cls, ref, ports, gate=gate, batch=batch,
                                     generator=None, centerline=centerline)
        if cls in (Xpbd, OffsetDefault, ValidityDefault) and \
                isinstance(ref.params, _MappingABC) and "half_width" in ref.params:
            raise PlanError(
                f"{_label(ref)}: half_width is no longer a {ref.kind}.{ref.name} param "
                f"(0.2.0.dev4): the half-width is cl.half_width, written by the width "
                f"stage (presets.track(half_width=...) / width.constant)")
        params = _coerce(cls.Params, ref.params, what=_label(ref), label="params")
        params.validate(slot_layout)
        _check_values(params)
        if cls is ElevationFlat and float(params.z_base) != 0.0 \
                and not str(ports.get("z", "cl.z")).startswith("gates."):
            raise PlanError(f"{_label(ref)}: z_base={params.z_base!r} sets gate altitudes "
                            f"(gate pipelines); a track's flat altitude is lift.flat's "
                            f"z_base (presets.track(z_base=...))")
        slot = _Slot(i, sid, ref, cls, None, params, {}, {}, builtin, ports=ports,
                     layout=slot_layout, centerline=centerline)
        if "anchors.xy" in {ports.get(p, ch) for p, ch in dict(cls.writes).items()}:
            slot.capacity = _check_capacity(cls, cls().capacity(_static_view(params),
                                                                slot_layout))
            anchored = True
        slots.append(slot)
    _check_agreement(slots)
    return slots


def _check_agreement(slots) -> None:
    """Stages baking a shared half-width or gate radius agree on its value."""
    for field, why in _AGREE.items():
        vals = {}
        for s in slots:
            fields = getattr(type(s.params), "__dataclass_fields__", {})
            if s.generator is not None or s.params is None or field not in fields:
                continue
            v = getattr(s.params, field)
            vals[s.id] = v
        if len({float(v) for v in vals.values()}) > 1:
            raise PlanError(f"the stages disagree on {field}: {vals} ({why})")


def _gen_slot(slots) -> _Slot:
    """The generator slot (preceded only by its randomizers)."""
    return next(s for s in slots if s.generator is not None)


def _check_gate_plan(spec, slots, registry) -> int:
    """The gate Program's anchors / order / carry / validity rules (before allocating);
    returns ``A`` (the anchors' rows per env, 0 without an anchors producer)."""
    from ..plugin import registry as _default_registry  # noqa: PLC0415
    from ..stages.gates import OrderRaw, _orderings_of, _preferred  # noqa: PLC0415

    reg = _default_registry if registry is None else registry
    G = int(spec.batch.max_gates)
    gen = _gen_slot(slots)
    producers = [s for s in slots if s.capacity is not None]
    A = producers[0].capacity["gates"] if producers else 0
    name = gen.ref.name
    for s in producers:
        cap = s.capacity["gates"]
        what = (f"gate generator {s.ref.name!r}" if s.generator == "anchors" else
                f"{s.ref.kind} stage {s.ref.name!r}")
        if cap > G:
            raise PlanError(f"{_label(s.ref)}: BatchSpec.max_gates={G} is too small for "
                            f"{what}; required max_gates {cap}.")
    if producers:
        for s in slots:
            m = getattr(s.params, "min_gates", None) if s.generator is None else None
            if m is not None and int(m) > A:
                p = producers[0]
                if p.generator is not None:
                    what = (f"gate generator {p.ref.name!r}; generator can produce at "
                            f"most {A} gates.")
                else:
                    what = (f"{p.ref.kind} stage {p.ref.name!r}; it writes at most {A} "
                            f"anchors per env (its capacity()['gates']).")
                raise PlanError(f"{_label(s.ref)}: min_gates={m} is too large for {what}")
    orders = [s for s in slots if s.ref.kind == "order"]
    if gen.generator == "anchors":
        supported = _orderings_of(gen.cls, reg)
        preferred = _preferred(gen.cls).get("order")
        for s in orders:
            if s.ref.name not in supported:
                hint = f" (its preferred order is {preferred!r})" if preferred else ""
                raise PlanError(f"{_label(s.ref)}: gate generator {name!r} does not "
                                f"support gate_ordering {s.ref.name!r}; supported: "
                                f"{supported}{hint}")
    for s in slots:
        if s.ref.kind == "carry":
            bad = [o for o in orders if o.cls is not OrderRaw]
            if bad:
                o = bad[0]
                what = "the anchors attributes" if s.ref.name == "attributes" else \
                    f"anchors.{s.ref.name}"
                raise PlanError(f"{_label(s.ref)} carries {what} by anchor "
                                f"index, which needs order.raw; stage {o.id!r} is "
                                f"{o.ref.kind}.{o.ref.name} (it permutes the anchors)")
    # Roadmap PR13d: validity.gate_default checks the bars of every env that has one
    # using the actual per-gate half sizes.
    return A


def _check_provided(slots) -> None:
    """A gate generator's provided attribute must be read by a later stage (a hand-built
    or edited spec cannot silently discard what the generator provides); so must every
    per-anchor attribute a gate generator or a plugin stations stage writes
    (``anchors.z``, ``anchors.<pkg>.<name>``: ``carry.z`` / ``carry.attributes``)."""
    from ..stages.channels import is_plugin_channel  # noqa: PLC0415

    for w in slots:
        if not (w.generator == "anchors" or (w.ref.kind == "stations" and not w.builtin)):
            continue
        later = [s for s in slots if s.index > w.index]
        for ch in sorted(w.writes.values()):
            plugin = is_plugin_channel(ch) and ch.startswith("anchors.")
            stations_z = w.generator is None and ch == "anchors.z"
            if not (plugin or stations_z):
                continue
            if any(ch in s.reads.values() for s in later):
                continue
            stage = "carry.attributes" if plugin else "carry.z"
            raise PlanError(f"{_label(w.ref)} writes {ch}, but no stage reads it: carry it "
                            f"to the gate slots with {stage} after order.raw "
                            f"(presets.gates adds it)")
    gen = _gen_slot(slots)
    if gen.generator != "anchors":
        return
    after = [s for s in slots if s.index > gen.index]
    for attr in sorted(frozenset(gen.cls.provides)):
        ch = f"anchors.{attr}"
        if any(ch in s.reads.values() for s in after):
            continue
        target = f"gates.{attr}"
        other = next((s for s in after if target in s.writes.values()), None)
        text = (f"{_label(gen.ref)} provides {attr!r} ({ch}), but no stage reads it")
        if other is not None:
            text += (f"; stage {other.id!r} ({other.ref.kind}.{other.ref.name}) writes "
                     f"{target} instead: carry it with carry.{attr} (presets.gates drops "
                     f"the stages a generator provides)")
        else:
            text += f": carry it with carry.{attr}"
        raise PlanError(text)


def _capture_classes(slots, binding) -> list:
    """Each slot's ``CaptureClass``: the generator's from its binding (a Stage's
    ``capture_class`` of its static params; a legacy spec: STATIC if ``capturable`` else
    HOST), every other stage's ``capture_class`` of its (static) params."""
    from ..plugin.params import _static_view  # noqa: PLC0415
    from ..plugin.stage import CaptureClass  # noqa: PLC0415

    caps = []
    for s in slots:
        if s.generator is not None:
            caps.append(CaptureClass(binding.capture))
            continue
        got = s.cls.capture_class(_static_view(s.params))
        if not isinstance(got, CaptureClass):
            raise TypeError(f"{s.cls.__name__}.capture_class() must return a "
                            f"CaptureClass, got {got!r}")
        caps.append(got)
    return caps


def _host_label(s, binding) -> str:
    """How the ``require_caller_capturable`` refusal names a HOST slot."""
    from ..plugin.stage import _is_stage  # noqa: PLC0415

    if s.generator is not None and not _is_stage(binding.spec):
        return (f"{s.id!r} ({s.ref.kind} {s.ref.name!r}, {type(binding.spec).__name__} "
                f"capturable=False)")
    return f"{s.id!r} ({s.ref.kind}.{s.ref.name})"


def _check_caller_capturable(slots, caps, binding) -> None:
    """``PipelineSpec.require_caller_capturable``: no HOST slot (host-side, before
    anything is allocated)."""
    from ..plugin.stage import CaptureClass  # noqa: PLC0415

    host = [_host_label(s, binding) for s, cap in zip(slots, caps)
            if cap is CaptureClass.HOST]
    if host:
        raise PlanError(
            f"PipelineSpec.require_caller_capturable=True, but stage(s) "
            f"{', '.join(host)} {'is' if len(host) == 1 else 'are'} HOST (they read "
            f"device data back or run host control flow, so they run eagerly and refuse "
            f"a caller's capture): use STATIC / BOUNDED stages or drop "
            f"require_caller_capturable")


def _segments(slots, caps) -> tuple:
    """Planner rule 6: the maximal runs of consecutive slots of equal host-ness (HOST
    vs STATIC / BOUNDED), as :class:`~track_gen.pipeline.Segment` s."""
    from ..plugin.stage import CaptureClass  # noqa: PLC0415
    from .program import Segment  # noqa: PLC0415

    runs: list = []
    for s, cap in zip(slots, caps):
        host = cap is CaptureClass.HOST
        if runs and runs[-1][0] == host:
            runs[-1][1].append((s.id, cap))
        else:
            runs.append((host, [(s.id, cap)]))
    return tuple(Segment(i, max(c for _, c in members),
                         tuple(sid for sid, _ in members))
                 for i, (_, members) in enumerate(runs))


def _slot_info(s, cap, binding, dev):
    """The per-slot context of ``s`` (``track_gen.exec.host._SlotInfo``): its id, label,
    declared capture class (``None``: a legacy generator spec, unchecked) and, for a
    HOST Stage slot, its build-time ``[1]`` int32 host buffer (``HostOps.read_i32``)."""
    from ..exec.host import _SlotInfo  # noqa: PLC0415
    from ..plugin.stage import CaptureClass, _is_stage  # noqa: PLC0415

    legacy = s.generator is not None and not _is_stage(binding.spec)
    if legacy:
        label = f"{s.ref.kind} {s.ref.name!r} ({type(binding.spec).__name__})"
        declared = None
    else:
        cls = binding.spec if s.generator is not None else s.cls
        label = f"{s.ref.kind} {s.ref.name!r} ({cls.__module__}.{cls.__qualname__})"
        declared = cap
    i32 = None
    if cap is CaptureClass.HOST and not legacy:
        i32 = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=dev.is_cuda)
    return _SlotInfo(s.id, label, declared, str(dev.alias), i32)


def _missing_hint(ch: str, s: _Slot, slots, gate: bool) -> str:
    """A hint for the common mistakes behind a read nobody wrote."""
    if ch == "cl.half_width":
        return ("; the width stage runs before relax since 0.2.0.dev4 (generator, "
                "resample, width, relax, uniform, ...): move it, or insert "
                "StageRef('width', 'constant') before 'relax'")
    if ch in ("gates.cum", "gates.perim"):
        return ("; insert StageRef('gate_arclen', 'default') before it (presets.gates "
                "adds it for every elevation but flat)")
    if not gate:
        return ""
    gen = _gen_slot(slots)
    centerline = gen.generator == "centerline"
    has_stations = any(o.ref.kind == "stations" for o in slots)
    if centerline and not has_stations and (ch.startswith("anchors.")
                                            or ch.startswith("gates.")):
        return (f"; generator {gen.ref.name!r} is a centerline (track) generator: "
                f"insert StageRef('stations', 'raw', params={{'gates': G}}) after it "
                f"(presets.gates(source='stations') does), or set BatchSpec.max_gates="
                f"None for a track pipeline")
    if ch.split(".")[0] in ("cl", "band", "track"):
        if s.ref.kind == "validity":
            return (f"; validity.{s.ref.name} is a track check; the gate pipeline's "
                    f"built-in check is validity.gate_default (checks=('gate_default', "
                    f"...))")
        return (f"; {s.ref.kind}.{s.ref.name} runs on a centerline: in a gate pipeline it "
                f"needs the centerline sub-pipeline of presets.gates("
                f"source='relaxed_stations')")
    return ""


# The catalogue attributes a centerline generator provides, and the stage kind a
# preset drops for each (the second-writer hint).
_PROVIDED_SLOT = {"cl.z": ("z", "elevation"), "cl.half_width": ("half_width", "width")}


def _is_raw_family(ch: str) -> bool:
    return ch.startswith("raw.") and ch != "raw.xy"


def _carry_set(s: _Slot, carries, versions, images, later: set,
               carry_attr_after: bool) -> "tuple[list, list]":
    """The ``(src, dst)`` channels carrier ``s`` carries (static: from the channels
    written before it and the reads after it), and its extra read-only sources (the
    xyz stations' altitude)."""
    from ..stages.channels import family_key, is_plugin_channel  # noqa: PLC0415

    src_dom, dst_dom, mode = carries
    if mode == "index":                     # carry.attributes: anchors -> gates
        return [(ch, "gates." + family_key(ch)) for ch in versions
                if ch.startswith("anchors.") and is_plugin_channel(ch)], []
    if src_dom == "raw":
        candidates = [ch for ch in versions if _is_raw_family(ch)]
    else:                                   # cl: the catalogue families and the images
        candidates = [ch for ch in versions if ch in ("cl.half_width", "cl.z")
                      or (ch.startswith("cl.") and ch in images)]
    if mode == "all":                       # the resamples: every family
        if dst_dom == src_dom:
            return [(ch, ch) for ch in candidates], []
        return [(ch, f"{dst_dom}." + family_key(ch)) for ch in candidates], []
    # stations: a family is carried to anchors only when a later stage reads it.
    pairs = []
    for ch in candidates:
        if ch == "cl.half_width":
            continue
        dst = "anchors." + family_key(ch)
        if dst in later or (is_plugin_channel(ch) and carry_attr_after):
            pairs.append((ch, dst))
    extra = []
    if str(getattr(s.params, "spacing_metric", "xy")) == "xyz":
        z = f"{src_dom}.z"
        if z not in versions:
            raise PlanError(
                f"{_label(s.ref)}: spacing_metric='xyz' measures 3D arc length along the "
                f"loop, which carries no altitude: use a generator that provides z "
                f"(raw.z), or source='relaxed_stations' with a non-flat elevation")
        if z not in {src for src, _ in pairs}:
            extra.append(z)
    return pairs, extra


def _slot_private_channels(slot) -> dict:
    """Private channels declared by a built-in stage or built-in generator spec."""
    if not slot.builtin:
        return {}
    src = (
        getattr(slot.instance.binding, "spec", None)
        if slot.generator is not None and slot.instance is not None
        else slot.cls
    )
    return dict(getattr(src, "_private_channels", {}) or {})


def _private_channels_of(slots) -> dict:
    """All private channels declared by built-in stages/generators in ``slots``."""
    out: dict = {}
    for s in slots:
        out.update(_slot_private_channels(s))
    return out


def _plan_channels(slots, gate: bool = False) -> "dict[str, list[str]]":
    """Resolve the ports (and each carrier's implicit carry ports) and walk the channel
    versions; returns ``channel -> [writer ids]`` (the seed's writer is the prologue)."""
    from ..plugin.stage import _rewrite_problems, _write_rule_problem  # noqa: PLC0415
    from ..stages import CHANNELS, OPEN_KINDS, SEED  # noqa: PLC0415
    from ..stages.channels import (PER_CLASS, is_plugin_channel,  # noqa: PLC0415
                                   required_port_domain)

    private = _private_channels_of(slots)

    def known(ch) -> bool:
        return ch in CHANNELS or ch in private or is_plugin_channel(ch)

    versions: dict = {SEED: [_PROLOGUE]}
    images: dict = {}                    # carried image channel -> carrier id
    # What every later slot reads (after rewiring), and whether a carry.attributes
    # follows: the stations carry only the families read downstream.
    decl_read_sets = []
    for s in slots:
        r, _ = _decl(s)
        decl_read_sets.append({s.ports.get(p, ch) for p, ch in r.items()})
    later_reads, carry_attr_after = [], []
    acc, flag = set(), False
    for i in range(len(slots) - 1, -1, -1):
        later_reads.append(set(acc))
        carry_attr_after.append(flag)
        acc |= decl_read_sets[i]
        if getattr(slots[i].cls, "_carries", (None, None, None))[2] == "index":
            flag = True
    later_reads.reverse()
    carry_attr_after.reverse()
    for i, s in enumerate(slots):
        ref = s.ref
        ports = s.ports
        decl_reads, decl_writes = _decl(s)
        unknown = sorted(p for p in ref.ports if p not in decl_reads and p not in decl_writes)
        if unknown:
            raise PlanError(f"{_label(ref)}: ports {unknown} are not ports of the stage; "
                            f"read ports: {sorted(decl_reads)}, write ports: "
                            f"{sorted(decl_writes)}")
        for p, ch in decl_reads.items():
            dom = required_port_domain(ch)
            if dom is None:
                continue
            wired = ref.ports.get(p)
            if wired is None:
                example = f"{dom}.<pkg>.<name>"
                avail = sorted(c for c in versions
                               if c.startswith(dom + ".") and is_plugin_channel(c))
                hint = (f"; plugin channels written before it: {avail}" if avail else
                        f"; the {dom} image of a generator's raw.<pkg>.<name> is "
                        f"{dom}.<pkg>.<name>")
                raise PlanError(
                    f"{_label(ref)}: read port {p!r} ({ch}) must be wired: "
                    f"StageRef({ref.kind!r}, {ref.name!r}, ports={{{p!r}: {example!r}}})"
                    f"{hint}")
            if not wired.startswith(dom + ".") or required_port_domain(wired):
                raise PlanError(f"{_label(ref)}: read port {p!r} ({ch}) is wired to "
                                f"{wired!r}, not a {dom} channel")
            own = next((wp_ for wp_, wch in decl_writes.items()
                        if ports.get(wp_, wch) == wired), None)
            if own is not None:
                raise PlanError(
                    f"{_label(ref)}: read port {p!r} ({ch}) is wired to {wired!r}, which "
                    f"the stage itself writes (port {own!r}); a required read port names "
                    f"another stage's channel. Transforming {wired} in place (e.g. "
                    f"rescaling the current width) is a rewrite stage: one port that "
                    f"reads and writes it")
        for p, ch in ports.items():
            if not known(ch):
                raise PlanError(f"{_label(ref)}: port {p!r} is rewired to unknown channel "
                                f"{ch!r}; channels: {sorted(CHANNELS)} and plugin "
                                f"channels '<domain>.<package>.<name>'")
            declared = decl_reads.get(p, decl_writes.get(p))
            if declared not in CHANNELS or ch not in CHANNELS:
                continue                  # a plugin channel: its writer fixes the dtype
            a, b = CHANNELS[declared], CHANNELS[ch]
            if a.dtype is not b.dtype or PER_CLASS[a.per] != PER_CLASS[b.per]:
                raise PlanError(f"{_label(ref)}: port {p!r} ({declared!r}, "
                                f"{a.dtype.__name__} per={a.per!r}) cannot be rewired to "
                                f"{ch!r} ({b.dtype.__name__} per={b.per!r})")
        reads = {p: ports.get(p, ch) for p, ch in decl_reads.items()}
        writes = {p: ports.get(p, ch) for p, ch in decl_writes.items()}
        if ports:
            problems = _rewrite_problems(_label(ref), reads, writes)
            if problems:
                raise PlanError(problems[0])
            if ref.kind in OPEN_KINDS and not s.builtin:
                problem = _write_rule_problem(_label(ref), ref.kind, writes)
                if problem is not None:
                    raise PlanError(problem)
        carries = getattr(s.cls, "_carries", None) if s.generator is None else None
        if carries is not None:
            pairs, extra = _carry_set(s, carries, versions, images, later_reads[i],
                                      carry_attr_after[i])
            for src, dst in pairs:
                reads["~" + src] = src
                writes["~" + dst] = dst
            for src in extra:
                reads["~" + src] = src
            s.carries = tuple(pairs)
        own_private = _slot_private_channels(s)
        for p, ch in reads.items():
            if not known(ch) or (ch in private and ch not in own_private):
                raise PlanError(f"{_label(ref)} reads unknown channel {ch!r} (port {p!r})")
            if ch not in versions:
                raise PlanError(f"{_label(ref)} reads {ch!r} (port {p!r}), but no earlier "
                                f"stage writes it{_missing_hint(ch, s, slots, gate)}")
        seen: dict = {}
        for p, ch in writes.items():
            if not known(ch) or (ch in private and ch not in own_private):
                raise PlanError(f"{_label(ref)} writes unknown channel {ch!r} (port {p!r})")
            if ch == SEED:
                raise PlanError(f"{_label(ref)} writes {SEED!r}: only the Program's "
                                f"prologue writes it")
            if ch in seen:
                raise PlanError(f"{_label(ref)} writes {ch!r} through two ports "
                                f"({seen[ch]!r}, {p!r})")
            seen[ch] = p
            if ch in versions and ch not in reads.values():
                hint = ""
                if ch in images and ch in _PROVIDED_SLOT and \
                        f"raw.{_PROVIDED_SLOT[ch][0]}" in versions:
                    attr, kind = _PROVIDED_SLOT[ch]
                    hint = (f"; generator {_gen_slot(slots).ref.name!r} provides {attr} "
                            f"(raw.{attr} -> {ch}): drop the {kind} stage")
                raise PlanError(
                    f"{_label(ref)} writes {ch!r}, already written by stage "
                    f"{versions[ch][-1]!r}: a second writer must also read the channel "
                    f"(an in-place rewrite){hint}")
        for p, ch in writes.items():
            versions.setdefault(ch, []).append(s.id)
            if p.startswith("~"):
                images[ch] = s.id
        s.reads, s.writes = reads, writes
    _check_width_placement(slots)
    return versions


def _check_width_placement(slots) -> None:
    """A ``cl.half_width`` version written after the stage that writes
    ``track.half_width`` (the offset) would let validity check another width than the
    band the Track has."""
    offset = next((s for s in slots if "track.half_width" in s.writes.values()), None)
    if offset is None:
        return
    for s in slots:
        if s.index > offset.index and "cl.half_width" in s.writes.values():
            raise PlanError(f"stage {s.id!r} writes cl.half_width after {offset.id!r}: "
                            f"the band and Track.half_width come from {offset.id}'s read, "
                            f"so validity would check another width than the band; move "
                            f"it before {offset.id!r}")


# ---------------------------------------------------------------------------------------
# The result kinds (Track / GateSequence)
# ---------------------------------------------------------------------------------------

# Result fields a pipeline may leave without a writer (retained as NaN padding).
_OPTIONAL_EXPORTS = ("half_width",)


def _check_exports(writers) -> None:
    """Every Track field has a writer except half_width, whose concrete array stays
    NaN-filled in a pipeline without an offset."""
    from ..stages.track import TRACK_EXPORTS  # noqa: PLC0415

    missing = [f"Track.{field} ({' or '.join(chs)})"
               for field, chs in TRACK_EXPORTS.items()
               if field not in _OPTIONAL_EXPORTS and not any(ch in writers for ch in chs)]
    if missing:
        raise PlanError(f"no stage writes {', '.join(missing)}: every Track field needs "
                        f"a writer")


def _check_gate_exports(writers) -> None:
    """Every ``GateSequence`` field has a writer."""
    from ..stages.gates import GATE_EXPORTS  # noqa: PLC0415

    missing = [f"GateSequence.{field} ({' or '.join(chs)})"
               for field, chs in GATE_EXPORTS.items()
               if not any(ch in writers for ch in chs)]
    if missing:
        raise PlanError(f"no stage writes {', '.join(missing)}: every GateSequence field "
                        f"needs a writer")


def _export_sources(writers, exports=None, own_valid: str = "track.valid") -> \
        "dict[str, str | None]":
    """``result field -> the channel whose FINAL version is the field's array`` (the
    first written of its candidates), or ``None`` for a field the commit writes:
    ``valid`` when the built-in check (``validity.default`` / ``validity.gate_default``,
    whose own flag is ``own_valid``) is not also the last writer of ``valid.fail`` (a
    plugin check ran after it, or none ran). A field without any writer is absent (only
    reachable when the exports check is lifted)."""
    from ..stages.channels import FAIL  # noqa: PLC0415
    from ..stages.track import TRACK_EXPORTS  # noqa: PLC0415

    exports = TRACK_EXPORTS if exports is None else exports
    out: dict = {}
    for field, chs in exports.items():
        if field == "valid":
            if own_valid in writers and FAIL in writers and \
                    writers[own_valid][-1] == writers[FAIL][-1]:
                out[field] = own_valid
            elif FAIL in writers:
                out[field] = None                     # derived: fail_mask == 0
            elif own_valid in writers:
                out[field] = own_valid
            continue
        ch = next((c for c in chs if c in writers), None)
        if ch is not None:
            out[field] = ch
    return out


def _check_fail_start(slots, writers) -> None:
    """``valid.fail`` starts at ``validity.default``: until the split built-in checks
    exist, a stage that starts the bitmask in its place (writes ``valid.fail`` without
    reading it) drops the generator, turning, thickness and truncation checks, so a
    truncated loop would pass (truncation must fail closed)."""
    from ..stages.channels import FAIL  # noqa: PLC0415
    from ..stages.track import ValidityDefault  # noqa: PLC0415

    first = writers.get(FAIL, (None,))[0]
    slot = next((s for s in slots if s.id == first), None)
    if slot is not None and slot.cls is not ValidityDefault:
        raise PlanError(
            f"{_label(slot.ref)} starts valid.fail (writes it without reading it) in "
            f"place of validity.default, which would drop the built-in generator, "
            f"turning, thickness and truncation checks; keep 'default' first "
            f"(checks=('default', {slot.ref.name!r})) and read valid.fail in the check "
            f"(fail_out = fail_in | own). Replacing validity.default arrives with the "
            f"split built-in checks")


def _check_post_validity_contracts(slots, writers, gate: bool) -> None:
    """Enforce ``_required_post_validity`` and ``_post_validity_contract`` hooks
    declared by built-in generators and post-validity stages (track pipelines)."""
    from ..stages.track import WidthConstant  # noqa: PLC0415

    if gate:
        return
    gen = _gen_slot(slots)
    spec = getattr(getattr(gen.instance, "binding", None), "spec", None)
    # Generic static hint: any generator may inspect b._plan_hint("constant_half_width")
    # when a constant width stage is the final pre-validity writer of cl.half_width.
    first_validity = next(
        (s.index for s in slots if s.ref.kind == "validity"), len(slots))
    widths = [s for s in slots[:first_validity]
              if "cl.half_width" in s.writes.values()
              and getattr(s.cls, "_carries", None) is None]
    if widths and widths[-1].cls is WidthConstant:
        gen.instance.plan_hints["constant_half_width"] = float(
            widths[-1].params.half_width)
    required = tuple(getattr(spec, "_required_post_validity", ()) or ()) if gen.builtin \
        else ()
    for kind, name in required:
        checks = [s for s in slots if s.ref.kind == kind and s.ref.name == name]
        if not checks:
            raise PlanError(
                f"{_label(gen.ref)} requires {kind}.{name} to validate its "
                f"post-validity contract")
        check = checks[-1]
        contract = getattr(check.cls, "_post_validity_contract", None)
        if contract is None:
            continue
        if contract.required_channel is not None:
            ch = contract.required_channel
            if contract.single_writer_channel and writers.get(ch) != [gen.id]:
                raise PlanError(
                    f"{_label(gen.ref)}: metadata channel {ch!r} must come "
                    f"directly from the generator")
        for port, expected in contract.locked_read_ports.items():
            if check.reads.get(port) != expected:
                raise PlanError(
                    f"{_label(gen.ref)}: {_label(check.ref)} must read the final "
                    f"{expected} through port {port!r}")
        geometry = frozenset(contract.frozen_channels_after)
        for s in slots[check.index + 1:]:
            if geometry.intersection(s.writes.values()):
                raise PlanError(
                    f"{_label(gen.ref)}: geometry changes after {_label(check.ref)} "
                    f"in {_label(s.ref)}; move it before {_label(check.ref)}")
        for output, (port, expected) in contract.required_lift_sources.items():
            owner = writers.get(output, (None,))[-1]
            lift = next((s for s in slots if s.id == owner), None)
            source_owner = writers.get(expected, (None,))[-1]
            source = next((s for s in slots if s.id == source_owner), None)
            if lift is None or lift.ref.kind != "lift" \
                    or lift.reads.get(port) != expected \
                    or source is None or source.index >= lift.index:
                raise PlanError(
                    f"{_label(gen.ref)}: lift must export the final checked "
                    f"{expected}")


def _check_gate_fail_start(slots, writers) -> None:
    """``valid.fail`` starts at ``validity.gate_default`` in a gate Program."""
    from ..stages.channels import FAIL  # noqa: PLC0415
    from ..stages.gates import GateValidityDefault  # noqa: PLC0415

    first = writers.get(FAIL, (None,))[0]
    slot = next((s for s in slots if s.id == first), None)
    if slot is not None and slot.cls is not GateValidityDefault:
        raise PlanError(
            f"{_label(slot.ref)} starts valid.fail (writes it without reading it) in "
            f"place of validity.gate_default, which would drop the built-in count, "
            f"finite, tangent, spacing, crossing and grade checks; keep 'gate_default' "
            f"first (checks=('gate_default', {slot.ref.name!r})) and read valid.fail in "
            f"the check (fail_out = fail_in | own)")


def _check_flat_lift(slots) -> None:
    """``lift.flat`` lifts at a constant ``z_base`` and ignores ``cl.z``: refuse it after
    a ``cl.z`` writer other than ``elevation.flat`` (the geometry would be flat while the
    validity grade check uses the elevation)."""
    from ..stages.track import ElevationFlat, LiftFlat  # noqa: PLC0415

    z_writers = []
    for s in slots:
        if s.cls is LiftFlat:
            other = [w for w in z_writers if w.cls is not ElevationFlat]
            if other:
                raise PlanError(f"{_label(s.ref)} ignores cl.z written by "
                                f"{_label(other[-1].ref)}; use lift.elevated")
        if "cl.z" in s.writes.values():
            z_writers.append(s)


def _check_result_out(out, cls, layout) -> None:
    """``out=``: every concrete field is required and validates against the Program's
    layout, including its stored layout (canonical device)."""
    from .._src.types import _validate_against  # noqa: PLC0415

    if not isinstance(out, cls):
        raise TypeError(f"out= must be a {cls.__name__} (this pipeline's result), got "
                        f"{type(out).__name__}")
    need = tuple(f for f, _, _ in cls._SCHEMA)
    _validate_against(out, need, "out", layout, "this pipeline")


def _check_out(out, layout) -> None:
    """``out=`` of a track Program, with complete required storage."""
    from .._src.types import Track  # noqa: PLC0415

    _check_result_out(out, Track, layout)


def _check_gate_out(out, layout) -> None:
    """``out=`` of a gate Program, with complete required storage."""
    from .._src.types import GateSequence  # noqa: PLC0415

    _check_result_out(out, GateSequence, layout)


@dataclasses.dataclass(frozen=True)
class _ResultKind:
    """What differs between a track and a gate Program."""

    exports: object
    own_valid: str
    check_exports: object
    check_fail_start: object
    check_out: object
    alloc: object
    commit_cls: object
    fields: tuple
    domain: str = "cl"          # the result's point domain (its attributes' prefix)


def _result_kind(gate: bool) -> _ResultKind:
    from ..stages import commit as _commit_mod  # noqa: PLC0415
    from ..stages import gates as _gates_mod  # noqa: PLC0415
    from ..stages import track as _track_mod  # noqa: PLC0415

    if gate:
        return _ResultKind(
            _gates_mod.GATE_EXPORTS, "gates.valid", _check_gate_exports,
            _check_gate_fail_start, _check_gate_out, _gates_mod._alloc_gate_sequence,
            _commit_mod._GateCommit,
            (*_commit_mod.GATE_POINT_FIELDS, *_commit_mod.GATE_ENV_FIELDS), "gates")
    return _ResultKind(
        _track_mod.TRACK_EXPORTS, "track.valid", _check_exports, _check_fail_start,
        _check_out, _track_mod._alloc_track, _commit_mod._Commit,
        (*_commit_mod.POINT_FIELDS, *_commit_mod.ENV_FIELDS))



def _plugin_params(slot) -> bool:
    """Whether ``slot``'s Params were declared by a plugin (not a built-in stage or
    generator: the generator slot's ``builtin`` flag is always set, so its Params class
    decides)."""
    if slot.generator is not None:
        return type(slot.params).__module__.split(".", 1)[0] != "track_gen"
    return not slot.builtin


def _check_param_writers(slots) -> list:
    """The ``randomize.*`` rules (host side, before any allocation): each draws a DYNAMIC
    float32 field of a later, existing, non-randomizer stage, at most one per field,
    with an initial range inside the field's declared ``lo`` / ``hi`` (compared in
    float32), and the target's cross-field draw rules
    (``Params._check_draws``: e.g. elevation randomizers whose ``z_min`` / ``z_max``
    can cross; run for every stage that has the hook, randomized or not). Returns
    ``[(writer slot, target slot, field)]``."""
    from ..plugin.params import _f32, _fields  # noqa: PLC0415

    def dynamic_f32(s):
        if s.params is None or getattr(s.cls, "_param_writer", False):
            return []
        return [f for f in _fields(type(s.params))
                if f.kind == "dynamic" and f.dtype is wp.float32]

    writers = [s for s in slots if getattr(s.cls, "_param_writer", False)]
    if not writers:
        _check_draws([], slots)
        return []
    by_id = {s.id: s for s in slots}

    def hint(t, field: str) -> str:
        h = _stage_hints(t, slots).get(field)
        return f" ({h})" if h else ""
    drawable = [f"{s.id}.{f.name}" for s in slots for f in dynamic_f32(s)]
    out, seen = [], {}
    for w in writers:
        target_id, name = str(w.params.stage), str(w.params.field)
        t = by_id.get(target_id)
        what = f"{target_id}.{name}"
        if t is None:
            raise PlanError(f"{_label(w.ref)} draws {what}, but the pipeline has no stage "
                            f"{target_id!r}; stages: {[s.id for s in slots]}")
        if getattr(t.cls, "_param_writer", False):
            raise PlanError(f"{_label(w.ref)} draws {what}: stage {target_id!r} is a "
                            f"randomizer; a randomizer draws another stage's params")
        if t.index < w.index:
            raise PlanError(f"{_label(w.ref)} draws {what}, so it must be listed before "
                            f"stage {target_id!r}: spec.insert_before({target_id!r}, ...)")
        fields = {f.name: f for f in _fields(type(t.params))} if t.params is not None \
            else {}
        fld = fields.get(name)
        if fld is None:
            dyn = sorted(f.name for f in fields.values() if f.kind == "dynamic")
            raise PlanError(f"{_label(w.ref)} draws {what}: stage {target_id!r} "
                            f"({t.ref.kind}.{t.ref.name}) has no param {name!r}; its "
                            f"dynamic fields: {dyn}{hint(t, name)}")
        if fld.kind != "dynamic":
            if _plugin_params(t):
                raise PlanError(f"{what} is static (declared with plugin.static): only "
                                f"plugin.dynamic float32 fields can be drawn; drawable "
                                f"fields in this pipeline: {drawable}{hint(t, name)}")
            raise PlanError(f"{what} is a static field (build a new generator to change "
                            f"it; its stage's documentation says why it is static): "
                            f"dynamic float32 fields in this pipeline: {drawable}"
                            f"{hint(t, name)}")
        if fld.dtype is not wp.float32:
            raise PlanError(f"{what} is {fld.dtype.__name__}: randomize.uniform draws "
                            f"float32 fields in 0.x")
        if (t.id, name) in seen:
            raise PlanError(f"stages {seen[(t.id, name)]!r} and {w.id!r} both draw {what}; "
                            f"at most one randomizer per field")
        seen[(t.id, name)] = w.id
        lo, hi = float(w.params.lo), float(w.params.hi)
        if (fld.lo is not None and _f32(lo) < _f32(fld.lo)) or \
                (fld.hi is not None and _f32(hi) > _f32(fld.hi)):
            raise PlanError(f"{_label(w.ref)}: the draw range [{lo}, {hi}] lies outside "
                            f"{what}'s declared range [{'-inf' if fld.lo is None else fld.lo}"
                            f", {'inf' if fld.hi is None else fld.hi}]")
        out.append((w, t, fld))
    _check_draws(out, slots)
    return out


def _check_draws(draws, slots) -> None:
    """Each stage's cross-field draw rules (the private Params hook ``_check_draws(
    params, ranges, randomized)``), for EVERY stage whose Params class
    defines it, drawn or not: ``ranges`` maps every drawn field of the stage (a
    randomizer's initial ``(lo, hi)``; empty when none)
    and ``randomized`` names the randomized ones (e.g. the elevation's inert-window
    warning needs the static window and the knob's drawn range alike). A
    ``ValueError`` becomes a ``PlanError`` naming the stage."""
    targets: dict = {}
    for s in slots:
        if s.params is not None and not getattr(s.cls, "_param_writer", False) and \
                getattr(type(s.params), "_check_draws", None) is not None:
            targets[s.id] = (s, {}, set())
    for w, t, fld in draws:
        entry = targets.setdefault(t.id, (t, {}, set()))
        entry[1][fld.name] = (float(w.params.lo), float(w.params.hi))
        entry[2].add(fld.name)
    for t, ranges, randomized in targets.values():
        hook = getattr(type(t.params), "_check_draws", None)
        if hook is None:
            continue
        try:
            hook(t.params, dict(ranges), frozenset(randomized))
        except ValueError as exc:
            raise PlanError(f"stage {t.id!r} ({t.ref.kind}.{t.ref.name}): {exc}") from None


def _draw_bounds(slot, drawn_for) -> "dict | None":
    """A randomizer's ``lo`` / ``hi`` take the declared range of the field it draws, so
    ``params[rid].set('hi', v)`` refuses a bound the kernel would clamp (a draw past the
    field's range would pile onto its bound). ``field -> (lo, hi, reason)``."""
    hit = drawn_for.get(slot.id)
    if hit is None:
        return None
    _, f_lo, f_hi = hit
    if f_lo == -float("inf") and f_hi == float("inf"):
        return None
    what = f"{slot.params.stage}.{slot.params.field}"
    lo = None if f_lo == -float("inf") else f_lo
    hi = None if f_hi == float("inf") else f_hi
    reason = (f"the declared range of {what} (the field this stage draws: a draw past it "
              f"would pile onto the bound)")
    return {"lo": (lo, hi, reason), "hi": (lo, hi, reason)}


def _stage_bounds(slot, drawn_for) -> dict:
    """The per-instance bounds of a stage's StageParams: its Params'
    ``_instance_bounds()`` (bezier / hull's ``min_num_points <= max_num_points``) and a
    randomizer's :func:`_draw_bounds`."""
    from ..plugin.params import _instance_bounds  # noqa: PLC0415

    return {**_instance_bounds(slot.params), **(_draw_bounds(slot, drawn_for) or {})}


#: Roadmap PR13d: the hint of ``generator.size`` on a gate generator whose gates a
#: ``normalize.extent`` stage re-normalizes (its size is the normalize stage's).
_RENORMALIZED_HINT = ("this gate generator is re-normalized by normalize.extent: use "
                      "normalize.size")


def _stage_hints(slot, slots) -> dict:
    """``field -> hint`` appended to the ``KeyError`` (``StageParams``) and the
    ``PlanError`` (a randomizer) of a per-env use of a field the stage has not as a
    dynamic one: its Params' ``_field_hints`` (external's ``size``, a
    point gate generator's ``min_num_points``), and ``size`` of a gate generator without
    one whose gates ``normalize.extent`` re-normalizes. No alias: one key per array."""
    from ..plugin.params import _declares_size, _field_hints  # noqa: PLC0415
    from ..stages.gates import NormalizeExtent  # noqa: PLC0415

    hints = _field_hints(slot.params)
    if slot.generator == "anchors" and not _declares_size(type(slot.params)) and \
            any(s.cls is NormalizeExtent for s in slots):
        hints.setdefault("size", _RENORMALIZED_HINT)
    return hints


def _check_renormalized_size(slots, draws) -> None:
    """Roadmap PR13d: one build-time ``UserWarning`` when a gate generator that declares
    ``size`` but whose gates ``normalize.extent`` re-normalizes gets a ``generator.size``
    randomizer or a construction value other than 1: the normalization rescales its
    gates to ``normalize.size``, so its own size has no effect (beyond rounding). A
    ``set()`` is not checked."""
    from ..plugin.params import _declares_size  # noqa: PLC0415
    from ..stages.gates import NormalizeExtent  # noqa: PLC0415

    gen = _gen_slot(slots)
    params = gen.params
    if gen.generator != "anchors" or params is None or \
            not _declares_size(type(params)) or \
            not any(s.cls is NormalizeExtent for s in slots):
        return
    drawn = any(t is gen and fld.name == "size" for _, t, fld in draws)
    try:
        one = float(params.size) == 1.0
    except (TypeError, ValueError):
        one = True
    if not drawn and one:
        return
    from .._types.runtime import _outside_track_gen_stacklevel

    what = "a generator.size randomizer" if drawn else f"generator.size={params.size!r}"
    warnings.warn(f"{what} has no effect on gate generator {gen.ref.name!r}: "
                  f"{_RENORMALIZED_HINT} (the normalization rescales its gates to "
                  f"normalize.size)", UserWarning, stacklevel=_outside_track_gen_stacklevel())


def _check_size_truncation(spec, slots, draws) -> None:
    """Roadmap PR13d: one build-time ``UserWarning`` when the centerline generator's
    ``size`` (a randomizer's ``hi``, else a construction value other than 1) exceeds
    ``(n_max - 1) * spacing / L_nom``, ``L_nom`` the generator's nominal maximum raw
    perimeter at size 1 (the built-ins' private ``_nominal_perimeter(scale, drawn)``:
    repulsive exact from its params, the others the measured longest loop at their
    default shape knobs, scaled by bezier / hull's corner capacity and hull's
    displacement; ``None`` where a shape knob it does not model
    differs from its default, and for a generator without one: not checked). Truncated
    envs fail validity (fail-closed); ``set()`` curricula and caller-graph writes are
    not checked. A heuristic: a warning, never an error."""
    gen = _gen_slot(slots)
    params = gen.params
    if gen.generator != "centerline" or params is None or \
            "size" not in getattr(type(params), "__dataclass_fields__", {}):
        return
    hook = getattr(params, "_nominal_perimeter", None)
    resample = next((s for s in slots if (s.ref.kind, s.ref.name)
                     == ("resample", "constant_spacing")), None)
    if not callable(hook) or resample is None:
        return
    drawn = {fld.name: float(w.params.hi) for w, t, fld in draws if t is gen}
    nominal = hook(float(spec.batch.scale), drawn)
    spacing = float(getattr(resample.params, "spacing", 0.0) or 0.0)
    if nominal is None or not 0.0 < nominal < math.inf or not 0.0 < spacing < math.inf:
        return
    if "size" in drawn:
        size = drawn["size"]
        what = f"generator.size drawn up to {size!r}"
    else:
        size = float(params.size)
        if size == 1.0:
            return
        what = f"generator.size={size!r}"
    n_max = int(spec.batch.n_max)
    room = (n_max - 1) * spacing
    # NaN-safe: a NaN size (a legal dynamic value: those envs fail validity) is not
    # checked.
    if not size * nominal > room or not math.isfinite(size):
        return
    from .._types.runtime import _outside_track_gen_stacklevel

    need = int(math.ceil(size * nominal / spacing)) + 1
    warnings.warn(f"{what} truncates at n_max={n_max} (nominal raw perimeter "
                  f"~{size * nominal:.1f} > (n_max - 1) * spacing = {room:.2f}): raise "
                  f"n_max to >= {need} or lower the range; truncated envs fail validity",
                  UserWarning, stacklevel=_outside_track_gen_stacklevel())


