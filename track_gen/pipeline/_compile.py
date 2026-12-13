"""Compile a validated :class:`PipelineSpec` into a built :class:`Program`."""
from __future__ import annotations

import dataclasses
import types

import warp as wp

from ..exec.context import LaunchContext
from ..exec.host import _SlotEnqueue
from ..exec.runner import _check_default_stream, ensure_not_capturing
from ..plugin.params import _fields, _new_param_table, _new_stage_params, _static_view
from ..plugin.stage import Layout, _close_builder, _new_builder
from ..stages.channels import FAIL
from ._allocate import (
    _Plan,
    _StagePlan,
    _check_overlap,
    _is_partial,
    _offset_seeds,
    _pad_value,
    _register_result,
    _result_attributes,
    _seed_state,
)
from ._validate import (
    PlanError,
    _GATE_GENERATOR,
    _GENERATOR,
    _OPTIONAL_EXPORTS,
    _PROLOGUE,
    _capture_classes,
    _check_caller_capturable,
    _check_flat_lift,
    _check_gate_plan,
    _check_param_writers,
    _check_post_validity_contracts,
    _check_provided,
    _check_renormalized_size,
    _check_size_truncation,
    _check_spec_shape,
    _check_topology,
    _export_sources,
    _gen_slot,
    _label,
    _plan_channels,
    _private_channels_of,
    _resolve,
    _result_kind,
    _segments,
    _slot_info,
    _stage_bounds,
    _stage_hints,
)
from .program import _PROGRAM_TOKEN, InputInfo, Program
from .spec import PipelineSpec

def _bind(spec: PipelineSpec, registry):
    """The generator binding of ``spec`` (its first stage): a gate generator through
    ``legacy.gate_generator_config(spec)``, a centerline generator (a track pipeline, or
    the stations source of a gate pipeline) through ``legacy.generator_config(spec)``."""
    from ._binding import bind_generator
    from . import legacy  # noqa: PLC0415

    if spec.stages[spec._generator_index()].kind == _GATE_GENERATOR:
        return bind_generator(_GATE_GENERATOR, legacy.gate_generator_config(spec),
                              registry=registry)
    return bind_generator(_GENERATOR, legacy.generator_config(spec), registry=registry)




def _build(spec: PipelineSpec, *, binding, seeds=None, out=None, stream=None,
           prepare: bool = True, owner=None, registry=None, register: bool = True):
    """:func:`build` with the generator already bound (the facades pass their own
    binding and run config, and ``register=False``: they register the result with
    :func:`_register_result` once their own construction, warm-up included, is done)."""
    from ._binding import _StageGenerator, param_table

    # -- 1-5: host-side checks, nothing allocated --------------------------------------
    _check_spec_shape(spec)
    _check_topology(spec, registry)
    batch = spec.batch
    gate = batch.max_gates is not None
    kind = _result_kind(gate)
    E = int(batch.num_envs)
    S = int(batch.max_gates) if gate else int(batch.n_max)
    dev = wp.get_device(batch.device)
    layout = Layout(E, S, str(dev), bool(batch.closed))
    slots = _resolve(spec, binding, layout, registry)
    draws = _check_param_writers(slots)
    _check_size_truncation(spec, slots, draws)
    _check_renormalized_size(slots, draws)
    A = _check_gate_plan(spec, slots, registry) if gate else 0
    caps = _capture_classes(slots, binding)
    if spec.require_caller_capturable:
        _check_caller_capturable(slots, caps, binding)
    writers = _plan_channels(slots, gate)
    _check_post_validity_contracts(slots, writers, gate)
    if gate:
        _check_provided(slots)
    kind.check_exports(writers)
    kind.check_fail_start(slots, writers)
    _check_flat_lift(slots)
    if out is not None:
        kind.check_out(out, layout)
        seeds = _offset_seeds(seeds, out)
    adapter = binding.pipeline_spec if isinstance(binding.pipeline_spec, _StageGenerator) \
        else None
    if adapter is not None:
        raw = int(adapter.raw_points)
    else:
        raw = int(getattr(binding.run_config, "num_points", 0) or 0) \
            if binding.kind == _GENERATOR else 0
    _check_default_stream(dev, stream)

    # -- 6: shared allocations (refuse a capture first; the seeds' own checks next) ---
    ensure_not_capturing(dev, default_stream=stream, label=binding.name)
    if out is not None:
        _check_overlap(out)       # after the capture refusal: it may gc.collect()
    seed_state = _seed_state(seeds, E, dev, stream)
    result = out if out is not None else kind.alloc(layout)
    # The final version of each exported channel IS the result's array (no copy).
    sources = _export_sources(writers, kind.exports, kind.own_valid)
    if "half_width" in kind.exports and "half_width" not in sources:
        # No offset writes this field: retain concrete storage with absent-band padding.
        LaunchContext.current(dev).fill(result.half_width, float("nan"))
    bound = {}
    for field, ch in sources.items():
        arr = getattr(result, field, None)
        if ch is not None and arr is not None:
            bound[ch] = arr
    # out.attributes (roadmap PR13b): a key is bound iff this Program exports its family
    # (decided at the final write of its result-domain channel, where the export is
    # fixed); every other key is filled once with its padding below and never written.
    out_attrs = dict(getattr(out, "attributes", None) or {}) if out is not None else {}
    seed = wp.empty(E, dtype=wp.int32, device=dev)
    regen_mask = wp.zeros(E, dtype=wp.int32, device=dev)
    plan = _Plan(layout, raw, dev, writers, bound, n_max=int(batch.n_max),
                 max_gates=batch.max_gates, anchors=A)
    plan.private_channels = _private_channels_of(slots)
    plan.bound_attrs = {f"{kind.domain}.{key}": arr for key, arr in out_attrs.items()}
    plan.slot_ids = [s.id for s in slots]
    plan.resamplers = tuple(s.index for s in slots if s.generator is None and getattr(
        s.cls, "_carries", (None, None, None))[:2] == ("cl", "cl"))
    plan.add("seed", -1, _PROLOGUE, seed)
    # randomize.*: ONE [E] float32 array per drawn field, filled with the target's
    # resolved value; it replaces the field's latch pair (unlatched, owned by its
    # randomizer).
    drawn: dict = {}                      # target id -> {field: array}
    drawn_by: dict = {}                   # target id -> {field: randomizer id}
    drawn_for: dict = {}                  # randomizer id -> (array, lo, hi)
    for w, t, fld in draws:
        arr = wp.full(E, float(getattr(t.params, fld.name)), dtype=wp.float32, device=dev)
        drawn.setdefault(t.id, {})[fld.name] = arr
        drawn_by.setdefault(t.id, {})[fld.name] = w.id
        f_lo = -float("inf") if fld.lo is None else float(fld.lo)
        f_hi = float("inf") if fld.hi is None else float(fld.hi)
        drawn_for[w.id] = (arr, f_lo, f_hi)
    # -- 7: build every stage, in order ------------------------------------------------
    enqueues, pairs, scratch, salts = [], [], {}, {}
    inputs = {"regen_mask": regen_mask}
    input_info = {"regen_mask": InputInfo("regen_mask", wp.int32, "env", E, False, None)}
    stage_params = {}
    gen_scratch = None
    for s, cap in zip(slots, caps):
        bound_gen = s.generator == "centerline"
        params = None if bound_gen else s.params
        mine = drawn.get(s.id, {})
        dynamic = {}
        if params is not None:
            for f in _fields(type(params)):
                if f.kind != "dynamic":
                    continue
                if f.name in mine:
                    dynamic[f.name] = (mine[f.name], mine[f.name])
                    continue
                v = getattr(params, f.name)
                v = float(v) if f.dtype is wp.float32 else int(v)
                dynamic[f.name] = (wp.full(E, v, dtype=f.dtype, device=dev),
                                   wp.full(E, v, dtype=f.dtype, device=dev))
        view = None if params is None else _static_view(params)
        instance = s.instance if s.instance is not None else s.cls()
        if bound_gen and s.generator == "centerline":
            instance.drawn = dict(mine)
        b = _new_builder(stage=instance, params=view, layout=s.layout, scale=batch.scale,
                         seed=seed, raw=raw, outputs={}, dynamic=dynamic, stage_id=s.id,
                         plan=plan.for_stage(s), capture=cap)
        b._drawn = drawn_for.get(s.id)
        enqueue = instance.build(b, view)
        _close_builder(b)
        if not callable(enqueue):
            raise TypeError(f"{type(instance).__name__}.build() must return an "
                            f"enqueue(ctx) callable, got {enqueue!r}")
        missing = sorted(p for p in s.writes if p not in b._written)
        if missing:
            raise PlanError(f"{_label(s.ref)} declares write ports {missing} but build() "
                            f"did not call b.write() for them")
        if s.ref.kind == "validity" and not plan.bits_of.get(s.id):
            raise PlanError(f"{_label(s.ref)} never called b.fail_bit(): a validity stage "
                            f"owns at least one fail bit")
        # Every stage runs inside its slot context (ctx.host(), the bounded_loop
        # declaration check and host poll); the wrapper itself emits nothing.
        enqueues.append(_SlotEnqueue(_slot_info(s, cap, binding, dev), enqueue))
        if bound_gen:
            gen_scratch = instance.scratch
            if adapter is not None:
                pairs.extend(adapter._pairs)
                stage_inputs = dict(adapter.inputs)
                stage_info = dict(adapter.input_info)
                stage_salts = dict(adapter._built.builder._salts)
            else:
                stage_inputs, stage_info, stage_salts = {}, {}, {}
        else:
            pairs.extend([pair for name, pair in dynamic.items() if name not in mine]
                         + list(b._inputs.values()))
            stage_inputs = {name: pair[0] for name, pair in b._inputs.items()}
            stage_info = {name: InputInfo(name, pair[0].dtype, "env", E, True, s.id)
                          for name, pair in b._inputs.items()}
            stage_salts = dict(b._salts)
            stage_params[s.id] = _new_stage_params(
                stage_id=s.id, params=s.params,
                arrays={name: pair[0] for name, pair in dynamic.items()},
                num_envs=E, device=str(dev), default_stream=stream,
                drawn=drawn_by.get(s.id), bounds=_stage_bounds(s, drawn_for),
                effective={name: pair[1] for name, pair in dynamic.items()},
                hints=_stage_hints(s, slots))
            if s.generator == "anchors":
                gen_scratch = types.MappingProxyType(
                    {k.split("/", 1)[1]: v for k, v in b._scratch.items()})
        for name, arr in stage_inputs.items():
            if name in inputs:
                raise PlanError(f"{_label(s.ref)}: input {name!r} is declared twice")
            inputs[name] = arr
            input_info[name] = stage_info[name]
        for stream_name, value in stage_salts.items():
            for (other, other_stream), v in salts.items():
                if v == value:
                    raise PlanError(f"{_label(s.ref)}: salt stream {stream_name!r} "
                                    f"collides with stage {other!r} stream "
                                    f"{other_stream!r} (0x{value:08x}); rename one")
            salts[(s.id, stream_name)] = value
        prefix = f"scratch:{s.id}/"
        scratch[s.id] = {k[len(prefix):] if k.startswith(prefix) else k: v
                         for k, v in b._scratch.items()}

    # -- 7b: the exported attributes (roadmap PR13a) ------------------------------------
    attributes, attribute_info = _result_attributes(plan, kind)
    if out is None and hasattr(result, "attributes"):
        result.attributes = types.MappingProxyType(dict(attributes))
    # out.attributes keys this Program does not bind: padded once, here (on Warp's
    # current stream, which the warm-up waits on), never written again. Only on a VIEW
    # of a larger result (a mixed batch, where another generator may export the key):
    # on the whole of its allocation nobody else writes it, so an unexported key is
    # refused as in 0.2.0.dev4 (a typo must not silently NaN-fill the caller's buffer).
    unbound = sorted(k for k in out_attrs if f"{kind.domain}.{k}" not in plan.bound_used)
    if unbound and not _is_partial(out):
        raise ValueError(f"out.attributes[{unbound[0]!r}]: this pipeline does not export "
                         f"{unbound[0]!r}; exported: {sorted(attributes)} (a key another "
                         f"pipeline exports is padded only on a view of a larger result, "
                         f"out=big.view(e0, e1): a mixed batch)")
    for key, arr in out_attrs.items():
        if f"{kind.domain}.{key}" in plan.bound_used:
            continue
        fam = plan.families.get(key)
        if fam is not None and fam.dtype is not arr.dtype:
            raise ValueError(f"out.attributes[{key!r}] is "
                             f"{getattr(arr.dtype, '__name__', arr.dtype)}; this "
                             f"pipeline's {key!r} attribute is "
                             f"{getattr(fam.dtype, '__name__', fam.dtype)}")
        LaunchContext.current(dev).fill(arr, _pad_value(arr.dtype))

    # -- 8: the commit (every result field has a source; else the result is not ours) --
    commit = None
    fields = kind.fields
    if all(f in sources or f in _OPTIONAL_EXPORTS for f in fields):
        # Required result arrays: fail_mask is the final valid.fail version;
        # half_width is the final track.half_width, or the result's NaN padding.
        targets = {f: getattr(result, f) for f in fields
                   if f not in ("fail_mask", "half_width")}
        targets["fail_mask"] = plan.current[FAIL]
        if "half_width" in fields:
            hw = plan.current.get("track.half_width")
            targets["half_width"] = hw if hw is not None else result.half_width
        commit = kind.commit_cls(
            targets=targets, E=E, S=S, device=dev, dummy_mask=regen_mask,
            poison=batch.on_invalid == "poison", derive_valid=sources["valid"] is None,
            attributes=attributes)
    if hasattr(result, "fail_bits"):
        result.fail_bits = types.MappingProxyType(dict(plan.fail_bits))
    if getattr(result, "layout", None) is None:
        result.layout = layout
    result._producer_stream = stream
    if out is None:
        result._env_offset = 0

    # -- 9: the Program ----------------------------------------------------------------
    if _GENERATOR in stage_params:
        gen_params = stage_params.pop(_GENERATOR)
    else:
        gen_params = param_table(binding, default_stream=stream,
                                 drawn=drawn_by.get(_GENERATOR),
                                 hints=_stage_hints(_gen_slot(slots), slots))[_GENERATOR]
    table = _new_param_table({_GENERATOR: gen_params, **stage_params})
    resolved = dataclasses.replace(spec, stages=tuple(
        dataclasses.replace(s.ref, params=s.params) for s in slots))
    program = Program(
        _token=_PROGRAM_TOKEN, spec=resolved, layout=layout, binding=binding,
        result=result, seeds=seed_state, seed=seed, inputs=inputs, params=table,
        pairs=pairs, enqueues=enqueues, versions=plan.versions, scratch=scratch,
        stage_ids=[s.id for s in slots],
        kinds={s.id: (s.ref.kind, s.ref.name) for s in slots}, gen_scratch=gen_scratch,
        stream=stream, owner=owner, commit=commit, fail_bits=plan.fail_bits,
        fail_owner=plan.fail_owner, capture_classes=caps,
        segments=_segments(slots, caps), on_invalid=batch.on_invalid, writers=writers,
        ports={s.id: (dict(s.reads), dict(s.writes)) for s in slots},
        attributes=attribute_info, input_info=input_info)
    if prepare:
        program.prepare()
    if register:
        # Only a usable Program holds its storage: a build (or warm-up) that raised
        # leaves nothing behind that would refuse a retry with the same out=.
        _register_result(program, result)
    return program
