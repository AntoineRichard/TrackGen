"""Resolve a :class:`~track_gen.pipeline.PipelineSpec`'s generator stage.

:func:`bind_generator` looks up the spec's generator :class:`~track_gen.plugin.Stage`,
resolves and validates its :class:`~track_gen.plugin.Params`, and adapts a centerline
generator Stage to the pipeline's stage-0 :class:`_GeneratorSlot`.

Host-only: binding allocates nothing and launches nothing.
"""
from __future__ import annotations

import dataclasses
import numbers
import types
from typing import Any, Callable, Mapping

import warp as wp

from .._types.runtime import _init
from ..exec.context import LaunchContext, resolve as _resolve_ctx
from ..ops.latch import _LATCH_ALL, _LATCH_MASKED
from ..plugin._registry import _params_class
from ..plugin.channels import CHANNELS
from ..plugin.params import (
    NoParams,
    ParamTable,
    _check_values,
    _coerce,
    _field_hints,
    _fields,
    _instance_bounds,
    _new_param_table,
    _new_stage_params,
    _static_view,
)
from ..plugin.stage import (
    _FAMILY_RESOLVER,
    CaptureClass,
    InputInfo,
    Layout,
    _close_builder,
    _declared_of,
    _is_raw_attribute,
    _is_stage,
    _new_builder,
)

_STAGE_ID = "generator"
_DEFAULT_RAW_POINTS = 256


@dataclasses.dataclass
class GeneratorBinding:
    kind: str                       # "generator" | "gate_generator"
    name: str
    spec: object                    # type[Stage]
    params: "Any | None"            # resolved + validated Params instance
    pipeline_spec: object           # _StageGenerator (centerline) or type[Stage] (gate)
    capturable: bool                # capture != HOST (may be recorded into a caller's graph)
    layout: Layout
    capture: CaptureClass = CaptureClass.STATIC
    writes: "Mapping[str, str]" = dataclasses.field(default_factory=dict)
    provides: frozenset = frozenset()


def bind_generator(spec, *, registry) -> GeneratorBinding:
    """Resolve and validate ``spec``'s generator stage (``spec.stages[spec._generator_index()]``).

    Raises (before anything is allocated): the registry's unknown-name / quarantine
    errors; ``TypeError`` for a wrong Params type or bad ``capture_class()`` return;
    ``ValueError`` for unknown param keys, a generator-specific ``Params.validate``
    failure, a ``lo``/``hi``/``choices`` violation, or invalid ``capacity()``.
    """
    if not hasattr(spec, "stages") or not hasattr(spec, "_generator_index"):
        raise TypeError(
            f"bind_generator expects a PipelineSpec, got {type(spec).__name__}"
        )
    idx = spec._generator_index()
    if not (0 <= idx < len(spec.stages)):
        raise ValueError(f"PipelineSpec has no generator stage at index {idx}")
    ref = spec.stages[idx]
    kind = ref.kind
    stage_cls = registry.get(kind, ref.name)
    if not _is_stage(stage_cls):
        raise TypeError(
            f"{kind} {ref.name!r} must be a Stage subclass, got {type(stage_cls).__name__}"
        )
    params_cls = _params_class(stage_cls) or NoParams
    _init()
    batch = spec.batch
    stride = int(batch.max_gates) if kind == "gate_generator" else int(batch.n_max)
    layout = Layout(int(batch.num_envs), stride, str(wp.get_device(batch.device)),
                    bool(batch.closed))
    label = kind.replace("_", " ")
    params = _coerce(params_cls, ref.params, what=f"{label} {ref.name!r}", label="params")
    params.validate(layout)
    _check_values(params)

    if kind == "gate_generator":
        cap = stage_cls.capture_class(_static_view(params))
        if not isinstance(cap, CaptureClass):
            raise TypeError(
                f"{stage_cls.__name__}.capture_class() must return a CaptureClass, "
                f"got {cap!r}"
            )
        return GeneratorBinding(
            kind=kind,
            name=str(ref.name),
            spec=stage_cls,
            params=params,
            pipeline_spec=stage_cls,
            capturable=cap != CaptureClass.HOST,
            layout=layout,
            capture=cap,
        )

    instance = stage_cls()
    view = _static_view(params)
    cap = stage_cls.capture_class(view)
    if not isinstance(cap, CaptureClass):
        raise TypeError(
            f"{stage_cls.__name__}.capture_class() must return a CaptureClass, "
            f"got {cap!r}"
        )
    capacity = dict(instance.capacity(view, layout) or {})
    unknown = sorted(str(k) for k in capacity if k != "raw")
    if unknown:
        raise ValueError(
            f"{stage_cls.__name__}.capacity() returned unknown keys {unknown}; "
            f"a generator Stage accepts ['raw']"
        )
    default_raw = ref.capacity.get("raw", _DEFAULT_RAW_POINTS)
    raw = capacity.get("raw", default_raw)
    if isinstance(raw, bool) or not isinstance(raw, numbers.Integral) or raw < 3:
        raise ValueError(
            f"{stage_cls.__name__}.capacity()['raw'] must be an int >= 3, got {raw!r}"
        )
    writes, provides = _declared_of(stage_cls, params)
    adapter = _StageGenerator(
        instance,
        stage_cls,
        params,
        layout,
        scale=float(batch.scale),
        raw_points=int(raw),
        capturable=cap != CaptureClass.HOST,
        capture=cap,
        writes=writes,
    )
    return GeneratorBinding(
        kind=kind,
        name=str(ref.name),
        spec=stage_cls,
        params=params,
        pipeline_spec=adapter,
        capturable=adapter.capturable,
        layout=layout,
        capture=cap,
        writes=writes,
        provides=provides,
    )


def param_table(binding: GeneratorBinding, *, default_stream=None,
                drawn=None, hints=None) -> ParamTable:
    """``{"generator": StageParams}`` of a bound generator."""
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
    """What a Stage generator's ``build`` produced."""

    stage: object
    builder: object
    enqueue: object
    scratch: Mapping[str, "wp.array"]


class _StageGenerator:
    """Adapts a centerline generator Stage to the pipeline's generator slot."""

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
        self.capture = capture
        self.inputs: Mapping[str, wp.array] = types.MappingProxyType({})
        self.input_info: Mapping[str, object] = types.MappingProxyType({})
        self.param_arrays: Mapping[str, wp.array] = types.MappingProxyType({})
        self.work_arrays: Mapping[str, wp.array] = types.MappingProxyType({})
        self.writes = dict(spec.writes) if writes is None else dict(writes)
        self._pairs: list = []
        self._built: "_BuiltStage | None" = None
        self._seed = self._out_xy = self._out_valid = None
        self._enqueue = None

    def __repr__(self) -> str:
        return f"<Stage generator {self.name!r} ({type(self.stage).__name__})>"

    def build(self, *, seed, out_xy, out_valid, resolve=None,
              drawn=None, plan_hints=None) -> _BuiltStage:
        """Allocate dynamic-param arrays, run ``Stage.build`` on a StageBuilder bound
        to the orchestrator-owned outputs, and check post-conditions."""
        if self._built is not None:
            raise RuntimeError(
                f"Stage generator {self.name!r} is already built; its "
                f"buffers are bound at build (construct a new generator)"
            )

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
        view = _static_view(self.params)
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
        b._outputs.pop(_FAMILY_RESOLVER, None)
        if not callable(enqueue):
            raise TypeError(
                f"{type(self.stage).__name__}.build() must return an "
                f"enqueue(ctx) callable, got {enqueue!r}"
            )
        written = b._written_channels
        if "raw.xy" not in written:
            raise ValueError(
                f"{type(self.stage).__name__}.build() must write 'raw.xy' "
                f"(b.write(port, wp.vec2f, per='raw'))"
            )
        if "gen.valid" not in written:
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
        """Copy live dynamic params / inputs into working copies."""
        E = self.layout.num_envs
        for live, work in self._pairs:
            if mask is None:
                ctx.launch(_LATCH_ALL[work.dtype], E, [live, work])
            else:
                ctx.launch(_LATCH_MASKED[work.dtype], E, [live, mask, work])

    def enqueue(self, ctx=None) -> None:
        if self._built is None:
            raise RuntimeError(
                f"Stage generator {self.name!r}: build() has not been called"
            )
        self._enqueue(_resolve_ctx(ctx, self.layout.device))


# ---------------------------------------------------------------------------------------
# The generator slot (stage 0 of a centerline pipeline)
# ---------------------------------------------------------------------------------------


def raw_attributes(binding) -> "list[str]":
    """The raw attribute channels a bound centerline generator Stage declares for its
    params (``raw.z``, ``raw.half_width``, ``raw.<pkg>.<name>``; ``Stage.declare``), in
    declaration order. ``binding`` may also be a generator class (its class-level
    ``writes``)."""
    if _is_stage(binding):
        writes = dict(binding.writes)
    elif _is_stage(getattr(binding, "spec", None)):
        writes = dict(binding.writes)
    else:
        return []
    return [ch for ch in writes.values() if _is_raw_attribute(ch)]


class _GeneratorSlot:
    """Stage 0: runs the bound centerline generator Stage."""

    kind = "generator"
    Params = NoParams
    reads = types.MappingProxyType({"seed": "seed"})
    writes = types.MappingProxyType({"xy": "raw.xy", "valid": "gen.valid"})

    def __init__(self, binding) -> None:
        self.binding = binding
        self.name = binding.name
        self.scratch = None
        self.plan_hints: dict = {}
        self.drawn: dict = {}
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
        adapter: _StageGenerator = binding.pipeline_spec
        seed = b.seed
        xy = b.write("xy", wp.vec2f, per="raw")
        valid = b.write("valid", wp.int32)
        private = getattr(binding.spec, "_private_channels", {})

        def resolve(channel, dtype, interp, export):
            if channel in CHANNELS:
                per = CHANNELS[channel].per
            elif channel in private:
                per = private[channel][1]
            else:
                per = "raw"
            return b.write(channel, dtype, per=per, interp=interp, export=export)

        self.scratch = adapter.build(
            seed=seed, out_xy=xy, out_valid=valid, resolve=resolve,
            drawn=self.drawn, plan_hints=self.plan_hints,
        )
        return adapter.enqueue
