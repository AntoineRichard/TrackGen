"""Resolve ``config.generator`` + ``config.generator_params`` into what a facade runs.

:func:`bind_generator` is the one place that looks a generator up, resolves its Params
(``generator_params`` or ``Params.from_legacy(config)``), validates them for the
selected generator only, and builds the two config snapshots a facade keeps:

- ``user_config``: the config AS PASSED, with a dict ``generator_params`` normalised to
  its Params instance (``TrackGenerator.config`` / ``GateGenerator.config``);
- ``run_config``: what the pipeline reads. For a built-in (flat-field Params) the
  resolved fields are written back onto it, so the generator functions keep reading
  their flat fields and outputs stay byte-identical; ``run_config.generator_params``
  is the resolved instance (a legacy spec with ``params=`` reads it there).

A :class:`~track_gen.plugin.Stage` generator is adapted to the context-aware
generator callable by :class:`_StageGenerator` (``alloc`` through a StageBuilder at build,
``generate`` = the stage's ``enqueue``), so the rest of the track pipeline is unchanged.
A gate generator Stage (``output="anchors"``) is bound as is: the planner
builds it like any other stage of the gate pipeline.

:class:`_GeneratorSlot` is the pipeline slot wrapper for stage 0 (centerline generators),
living here with :class:`_StageGenerator` so :mod:`track_gen.stages` stays completely
independent of generator binding.

Host-only: binding allocates nothing and launches nothing.
"""
from __future__ import annotations

import dataclasses
import numbers
import types
from typing import Any, Callable, Mapping

import warp as wp

from .._types.runtime import _init, _snapshot_config
from ..exec.context import LaunchContext, resolve as _resolve_ctx
from ..ops.latch import _LATCH_ALL, _LATCH_MASKED
from ..plugin._registry import _default_order, _params_class, _preferred
from ..plugin.channels import CHANNELS
from ..plugin.params import (NoParams, ParamTable, _check_values, _coerce,
                             _declares_size, _field_hints, _fields, _instance_bounds,
                             _new_param_table, _new_stage_params, _static_view)
from ..plugin.stage import (_FAMILY_RESOLVER, CaptureClass, InputInfo, Layout,
                            _close_builder, _declared_of, _is_raw_attribute, _is_stage,
                            _new_builder)

_STAGE_ID = "generator"


@dataclasses.dataclass
class GeneratorBinding:
    kind: str                       # "generator" | "gate_generator"
    name: str
    spec: object                    # GeneratorSpec | type[Stage]
    params: "Any | None"            # resolved + validated; None: a spec without params=
    user_config: object             # snapshot as passed (dict -> instance)
    run_config: object              # snapshot + built-in overlay; .generator_params = params
    pipeline_spec: object           # what the pipeline calls (the spec, or _StageGenerator)
    capturable: bool                # capture != HOST (may be recorded into a caller's graph)
    layout: Layout
    # The generator's CaptureClass: a Stage's capture_class(static params); a legacy
    # GeneratorSpec: STATIC if capturable else HOST.
    capture: CaptureClass = CaptureClass.STATIC
    # Roadmap PR13b: a centerline generator Stage's declared (writes, provides) for its
    # params (Stage.declare); ({}, frozenset()) for a legacy spec.
    writes: "Mapping[str, str]" = dataclasses.field(default_factory=dict)
    provides: frozenset = frozenset()


def _stride(kind: str, config) -> int:
    return int(config.max_gates) if kind == "gate_generator" else int(config.N_max)


def _is_flat(params) -> bool:
    from .._kernels.builtin_params import _FlatParams  # noqa: PLC0415

    return isinstance(params, _FlatParams)


def _with_flat_size(params, config, spec, kind: str):
    """Roadmap PR13d: the flat ``config.size`` (the INITIAL per-env size) on a plugin
    Stage's Params that declare ``size`` and that ``from_legacy`` left at the class
    default, as the built-ins' ``from_legacy`` maps it (the plugin ``size`` convention);
    the way ``legacy._legacy_params`` maps ``half_width``. Not on
    a gate generator re-normalized by ``normalize.extent``: that stage holds its size.
    Only a field that follows the convention (a dynamic ``float``, ``_declares_size``):
    a static or ``int`` ``size`` is the plugin's own, and ``_check_flat_size`` reports
    the mismatch."""
    fields = getattr(type(params), "__dataclass_fields__", {})
    size = getattr(config, "size", 1.0)
    if not _declares_size(type(params)) or isinstance(size, bool):
        return params
    try:
        if float(size) == 1.0:
            return params
    except (TypeError, ValueError, OverflowError):
        return params                    # left to the converters' checks
    if params.size != fields["size"].default or _size_erased(spec, kind):
        return params                    # from_legacy chose its own value
    return dataclasses.replace(params, size=size)


def _size_erased(spec, kind: str) -> bool:
    """A gate generator whose gates ``normalize.extent`` re-normalizes: the
    normalization erases a size of its own (the flat size goes to ``normalize.size``)."""
    if kind != "gate_generator":
        return False
    return _preferred(spec).get("normalize") == "extent"


def bind_generator(kind: str, config, *, registry) -> GeneratorBinding:
    """Resolve and validate ``config.generator`` / ``config.generator_params``.

    Raises (before the facade allocates anything): the registry's unknown-name /
    quarantine errors; ``TypeError`` for a wrong Params type; ``ValueError`` for
    unknown ``generator_params`` keys, a flat / ``generator_params`` conflict, a
    generator-specific rule (``Params.validate``) or a lo/hi/choices violation.
    """
    spec = registry.get(kind, config.generator)
    stage = _is_stage(spec)
    user_config = config
    if kind == "gate_generator" and getattr(config, "gate_ordering", "") is None:
        # GateGenConfig.gate_ordering=None: the generator's default order. Resolved here,
        # before anything reads the config (a legacy spec's Params.from_legacy included),
        # so no generator code ever sees None; gen.config keeps the config as passed.
        config = _snapshot_config(config)
        object.__setattr__(config, "gate_ordering", _default_order(spec, registry))
    # Stage.Params, or the params= class of a GeneratorSpec; a
    # duck-typed legacy spec's own ``params`` attribute is not a Params class.
    params_cls = _params_class(spec)
    _init()
    layout = Layout(int(config.num_envs), _stride(kind, config),
                    str(wp.get_device(config.device)))
    given = getattr(config, "generator_params", None)
    params = None
    if params_cls is not None or given is not None:
        params_cls = params_cls or NoParams
        label = kind.replace("_", " ")
        params = _coerce(params_cls, given, what=f"{label} {config.generator!r}", cfg=config)
        flat = _is_flat(params)
        if given is None and stage and not flat:
            params = _with_flat_size(params, config, spec, kind)
        if flat and given is not None:
            params._check_no_flat_conflict(config)
        params.validate(layout)
        if flat:
            params._check_legacy_config(config)
        _check_values(params)

    user = _snapshot_config(user_config)
    if given is not None:
        object.__setattr__(user, "generator_params", params)
    run = _snapshot_config(config)
    if params is not None:
        if _is_flat(params):
            params._apply_legacy(run)
        size_field = getattr(type(params), "__dataclass_fields__", {}).get("size")
        # Only a size that follows the per-env convention (a dynamic float) is ever
        # written: a static or int size is the plugin's own field.
        if given is None and size_field is not None and _declares_size(type(params)) and \
                params.size != size_field.default and _size_erased(spec, kind):
            # Roadmap PR13d: a from_legacy that mapped the flat size onto a size the
            # normalization erases; the run config keeps it (normalize.size's initial
            # value), the generator's own stays at its default (one key per array).
            params = dataclasses.replace(params, size=size_field.default)
        object.__setattr__(run, "generator_params", params)

    if stage and kind == "gate_generator":
        # An anchors Stage: the planner builds it as a stage of the gate pipeline (its
        # capacity is checked there); only the Params and the capture class here.
        cap = spec.capture_class(_static_view(params))
        if not isinstance(cap, CaptureClass):
            raise TypeError(f"{spec.__name__}.capture_class() must return a CaptureClass, "
                            f"got {cap!r}")
        return GeneratorBinding(kind, str(run.generator), spec, params, user, run, spec,
                                capturable=cap != CaptureClass.HOST,
                                layout=layout, capture=cap)
    if stage:
        instance = spec()
        # build / capacity / capture_class see the static fields only (_static_view).
        view = _static_view(params)
        cap = spec.capture_class(view)
        if not isinstance(cap, CaptureClass):
            raise TypeError(f"{spec.__name__}.capture_class() must return a CaptureClass, "
                            f"got {cap!r}")
        capacity = dict(instance.capacity(view, layout) or {})
        unknown = sorted(str(k) for k in capacity if k != "raw")
        if unknown:
            raise ValueError(f"{spec.__name__}.capacity() returned unknown keys {unknown}; "
                             f"a generator Stage accepts ['raw']")
        raw = capacity.get("raw", run.num_points)
        if isinstance(raw, bool) or not isinstance(raw, numbers.Integral) or raw < 3:
            raise ValueError(f"{spec.__name__}.capacity()['raw'] must be an int >= 3, "
                             f"got {raw!r}")
        writes, provides = _declared_of(spec, params)
        adapter = _StageGenerator(instance, spec, params, layout, scale=float(run.scale),
                                  raw_points=int(raw),
                                  capturable=cap != CaptureClass.HOST, capture=cap,
                                  writes=writes)
        return GeneratorBinding(kind, str(run.generator), spec, params, user, run, adapter,
                                capturable=adapter.capturable,
                                layout=layout, capture=cap, writes=writes,
                                provides=provides)
    capturable = bool(getattr(spec, "capturable", True))
    return GeneratorBinding(kind, str(run.generator), spec, params, user, run, spec,
                            capturable=capturable,
                            layout=layout,
                            capture=CaptureClass.STATIC if capturable else CaptureClass.HOST)


def param_table(binding: GeneratorBinding, *, default_stream=None,
                drawn=None, hints=None) -> ParamTable:
    """``{"generator": StageParams}`` of a bound generator (live dynamic arrays for a
    Stage generator, none for a legacy spec); ``drawn``: ``field -> randomizer id`` of
    the fields a ``randomize.*`` stage draws. Roadmap PR13d: the arrays the stage reads
    (``in_effect``: the working copies, the drawn arrays), its Params' per-instance bounds
    and field hints (``hints`` adds to them)."""
    adapter = binding.pipeline_spec
    stage = isinstance(adapter, _StageGenerator)
    arrays = adapter.param_arrays if stage else {}
    work = adapter.work_arrays if stage else {}
    layout = binding.layout
    return _new_param_table({_STAGE_ID: _new_stage_params(
        stage_id=_STAGE_ID, params=binding.params, arrays=arrays, num_envs=layout.num_envs,
        device=layout.device, default_stream=default_stream, drawn=drawn,
        bounds=_instance_bounds(binding.params), effective=work,
        hints={**_field_hints(binding.params), **dict(hints or {})})})


# ---------------------------------------------------------------------------------------
# The Stage adapter
# ---------------------------------------------------------------------------------------


@dataclasses.dataclass
class _BuiltStage:
    """What a Stage generator's ``build`` produced (``TrackGenerator._scratch.gen``)."""

    stage: object
    builder: object
    enqueue: object
    scratch: Mapping[str, "wp.array"]


class _StageGenerator:
    """Adapts a Stage generator to the accepts-ctx ``GeneratorSpec`` call the pipeline
    makes. Built once (:meth:`build`, by the pipeline's generator slot, or by the PR9
    ``_inflate_warp_alloc``)."""

    def __init__(self, stage, spec, params, layout: Layout, *, scale: float,
                 raw_points: int, capturable: bool, capture=None,
                 writes: "Mapping[str, str] | None" = None) -> None:
        self.stage = stage
        self.spec = spec
        self.name = str(spec.name)
        self.params = params
        self.layout = layout
        self.scale = float(scale)
        self.raw_points = int(raw_points)
        self.capturable = bool(capturable)
        self.capture = capture                  # its resolved CaptureClass
        self.inputs: Mapping[str, wp.array] = types.MappingProxyType({})
        # name -> pipeline.InputInfo (latched per="env" / unlatched per="raw" inputs)
        self.input_info: Mapping[str, object] = types.MappingProxyType({})
        self.param_arrays: Mapping[str, wp.array] = types.MappingProxyType({})
        # field -> the array the stage reads (its working copy, or the drawn array):
        # StageParams.in_effect (roadmap PR13d).
        self.work_arrays: Mapping[str, wp.array] = types.MappingProxyType({})
        # The generator's declared writes for its params (Stage.declare).
        self.writes = dict(spec.writes) if writes is None else dict(writes)
        self._pairs: list = []                  # (live, work): the latched arrays only
        self._built: "_BuiltStage | None" = None
        self._seed = self._out_xy = self._out_valid = None
        self._enqueue = None

    def __repr__(self) -> str:
        return f"<Stage generator {self.name!r} ({type(self.stage).__name__})>"

    def alloc_scratch(self, config):
        raise TypeError("Stage generators allocate through their StageBuilder; they run "
                        "through TrackGenerator")

    def build(self, *, seed, out_xy, out_valid, resolve=None,
              drawn=None, plan_hints=None) -> _BuiltStage:
        """Allocate the dynamic-param arrays, run ``Stage.build`` on a StageBuilder bound
        to the orchestrator-owned outputs, and check its post-conditions. ``resolve``
        (the pipeline's generator slot): ``resolve(channel, dtype, interp,
        export) -> wp.array`` allocates a raw attribute (``raw.z``, ``raw.half_width``,
        ``raw.<pkg>.<name>``) as a pipeline channel; without it (the PR9 reference
        composition) the builder allocates it privately (nothing carries it there).
        ``drawn``: ``field -> [E] array`` of the dynamic fields a
        ``randomize.*`` stage draws: that single array replaces the field's latch pair
        (unlatched)."""
        if self._built is not None:
            raise RuntimeError(f"Stage generator {self.name!r} is already built; its "
                               f"buffers are bound at build (construct a new generator)")

        E, dev = self.layout.num_envs, self.layout.device
        drawn = dict(drawn or {})
        dynamic = {}
        if self.params is not None:
            for f in _fields(type(self.params)):
                if f.kind != "dynamic":
                    continue
                if f.name in drawn:
                    dynamic[f.name] = (drawn[f.name], drawn[f.name])
                    continue
                value = getattr(self.params, f.name)
                value = float(value) if f.dtype is wp.float32 else int(value)
                dynamic[f.name] = (wp.full(E, value, dtype=f.dtype, device=dev),
                                   wp.full(E, value, dtype=f.dtype, device=dev))
        view = _static_view(self.params)              # dynamic fields raise
        outputs = {"raw.xy": out_xy, "gen.valid": out_valid}
        if resolve is not None:
            outputs[_FAMILY_RESOLVER] = resolve
        b = _new_builder(stage=self.stage, params=view, layout=self.layout,
                         scale=self.scale, seed=seed, raw=self.raw_points,
                         outputs=outputs, dynamic=dynamic, stage_id=_STAGE_ID,
                         capture=self.capture, plan_hints=plan_hints)
        b._declared_writes = types.MappingProxyType(dict(self.writes))
        enqueue = self.stage.build(b, view)
        _close_builder(b)
        # The resolver is a build-time hook (it holds the pipeline's plan): drop it.
        b._outputs.pop(_FAMILY_RESOLVER, None)
        if not callable(enqueue):
            raise TypeError(f"{type(self.stage).__name__}.build() must return an "
                            f"enqueue(ctx) callable, got {enqueue!r}")
        written = b._written_channels
        if "raw.xy" not in written:
            raise ValueError(f"{type(self.stage).__name__}.build() must write 'raw.xy' "
                             f"(b.write(port, wp.vec2f, per='raw'))")
        if "gen.valid" not in written:
            # Nothing else writes it: set it once, at build.
            LaunchContext.current(dev).fill(out_valid, 1)
        self._seed, self._out_xy, self._out_valid = seed, out_xy, out_valid
        self._enqueue = enqueue

        self.param_arrays = types.MappingProxyType(
            {name: pair[0] for name, pair in dynamic.items()})
        self.work_arrays = types.MappingProxyType(
            {name: pair[1] for name, pair in dynamic.items()})
        self.inputs = types.MappingProxyType(
            {**{name: pair[0] for name, pair in b._inputs.items()}, **b._raw_inputs})
        self.input_info = types.MappingProxyType({
            **{name: InputInfo(name, pair[0].dtype, "env", E, True, _STAGE_ID)
               for name, pair in b._inputs.items()},
            **{name: InputInfo(name, arr.dtype, "raw", int(arr.shape[0]), False,
                               _STAGE_ID) for name, arr in b._raw_inputs.items()}})
        self._pairs = [pair for name, pair in dynamic.items() if name not in drawn] + \
            list(b._inputs.values())
        self._built = _BuiltStage(stage=self.stage, builder=b, enqueue=enqueue,
                                  scratch=types.MappingProxyType(dict(b._scratch)))
        return self._built

    def latch(self, ctx, mask) -> None:
        """Copy the live dynamic params / inputs into the stage's working copies, for
        every env (``mask is None``) or where ``mask[e] != 0``: one launch per pair,
        recorded right after the effective-seed prologue."""
        E = self.layout.num_envs
        for live, work in self._pairs:
            if mask is None:
                ctx.launch(_LATCH_ALL[work.dtype], E, [live, work])
            else:
                ctx.launch(_LATCH_MASKED[work.dtype], E, [live, mask, work])

    def generate(self, seeds_wp, config, out_centerline, out_valid_wp, scratch,
                 ctx=None) -> None:
        if self._built is None or out_centerline is not self._out_xy \
                or out_valid_wp is not self._out_valid:
            raise RuntimeError(f"Stage generator {self.name!r}: its output buffers are "
                               f"bound at build; run it through TrackGenerator")
        ctx = _resolve_ctx(ctx, self.layout.device)
        if seeds_wp is not self._seed:
            ctx.copy(self._seed, seeds_wp)          # private direct calls only
        self._enqueue(ctx)


# ---------------------------------------------------------------------------------------
# The generator slot (stage 0 of a centerline pipeline)
# ---------------------------------------------------------------------------------------


def raw_attributes(binding) -> "list[str]":
    """The raw attribute channels a bound centerline generator Stage declares for its
    params (``raw.z``, ``raw.half_width``, ``raw.<pkg>.<name>``; ``Stage.declare``), in
    declaration order; ``[]`` for a legacy spec. ``binding`` may also be a generator
    class (its class-level ``writes``)."""
    if _is_stage(binding):
        writes = dict(binding.writes)
    elif _is_stage(getattr(binding, "spec", None)):
        writes = dict(binding.writes)
    else:
        return []
    return [ch for ch in writes.values() if _is_raw_attribute(ch)]


class _GeneratorSlot:
    """Stage 0: runs the bound generator as in the frozen PR9 composition in
    ``tests/_reference_generators``.

    A Stage plugin (its ``_StageGenerator`` adapter) is built on the PR8 builder code
    path (``adapter.build``) bound to this slot's ``raw.xy`` / ``gen.valid`` versions and
    the Program's seed; a ``GeneratorSpec`` gets ``alloc_scratch(run_config)`` and its
    ``generate`` with the required ``ctx=`` argument.
    """

    kind = "generator"
    Params = NoParams
    reads = types.MappingProxyType({"seed": "seed"})
    writes = types.MappingProxyType({"xy": "raw.xy", "valid": "gen.valid"})

    def __init__(self, binding) -> None:
        self.binding = binding
        self.name = binding.name
        self.scratch = None            # the generator's private scratch (_scratch.gen)
        self.plan_hints: dict = {}     # read-only hints supplied by the planner
        # The fields a randomize.* stage draws: field -> [E] array (set by the planner).
        self.drawn: dict = {}
        # A Stage generator's raw attributes (roadmap PR13a): one write port each, named
        # after its channel (the planner carries them; static, before any build). Its
        # DECLARED writes for its params (Stage.declare, roadmap PR13b).
        attrs = raw_attributes(binding)
        private = getattr(binding.spec, "_private_channels", {})
        for ch in binding.writes.values():
            if ch in private and ch not in attrs:
                attrs.append(ch)
        if attrs:
            self.writes = types.MappingProxyType(
                {"xy": "raw.xy", "valid": "gen.valid", **{ch: ch for ch in attrs}})

    def build(self, b, params) -> Callable:
        binding = self.binding
        spec, run_cfg = binding.pipeline_spec, binding.run_config
        seed = b.seed
        xy = b.write("xy", wp.vec2f, per="raw")
        valid = b.write("valid", wp.int32)
        if isinstance(spec, _StageGenerator):
            private = getattr(binding.spec, "_private_channels", {})

            def resolve(channel, dtype, interp, export):
                if channel in CHANNELS:
                    per = CHANNELS[channel].per
                elif channel in private:
                    per = private[channel][1]
                else:
                    per = "raw"
                return b.write(channel, dtype, per=per, interp=interp, export=export)
            gen = spec.build(seed=seed, out_xy=xy, out_valid=valid, resolve=resolve,
                             drawn=self.drawn, plan_hints=self.plan_hints)
        else:
            gen = spec.alloc_scratch(run_cfg)
        self.scratch = gen
        generate = spec.generate

        def enqueue(ctx):
            generate(seed, run_cfg, out_centerline=xy, out_valid_wp=valid,
                     scratch=gen, ctx=ctx)
        return enqueue
