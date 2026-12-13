"""The planner: :func:`build` turns a :class:`PipelineSpec` into a :class:`Program`.

The spec rules are checked host-side before anything is allocated (:class:`PlanError`,
a ``ValueError``; the stages' params keep their own ``ValueError`` / ``TypeError``, and
an unknown generator raises the registry's own ``ValueError``); then the planner
allocates every channel version once, namespaces each stage's scratch, runs every
``Stage.build`` once and binds the result. The build-time rules (each stage's write
ports, its fail bits, a plugin channel's dtype) are checked right after the stage's
``build`` (a ``PlanError`` raised after allocation).

Stages of the kinds open to plugins (``relax``, ``width``, ``elevation``, ``validity``,
``order``, ``stations``) are resolved through the plugin registry; the others
(``resample``, ``frames``, ``offset``, ``lift``, and the gate pipeline's ``normalize``,
``carry``, ``gate_relax``, ``gate_arclen``, ``tangents``, ``gate_frames``) from
TrackGen's built-in catalogue.

Channel carry: the resamples and the built-in stations carry the
per-point channels of their source loop to their output points (``raw.<attr>`` ->
``cl.<attr>`` -> uniform ``cl.<attr>`` -> ``anchors.<attr>`` -> ``gates.<attr>``). Which
families each carrier carries is static, computed here from the declared writes and
reads before any allocation, and appears as the carrier's implicit ports (``~<channel>``)
in :attr:`Program.channels <track_gen.pipeline.Program.channels>`, the read-before-write
and second-writer rules and the exports.

Rule 6: the stages are grouped into segments of equal host-ness
(``CaptureClass.HOST`` vs ``STATIC`` / ``BOUNDED``, :attr:`Program.segments
<track_gen.pipeline.Program.segments>`); ``PipelineSpec.require_caller_capturable``
refuses any HOST stage, host-side. Every stage's ``enqueue`` runs inside its slot context
(its id and declared capture class: ``ctx.host()`` and the ``ctx.bounded_loop``
declaration check read it).

One planner, two result kinds: ``BatchSpec.max_gates=None`` plans a
track Program (its result a ``Track``), an int a gate Program (a ``GateSequence``). In a
gate Program each stage runs on one point domain: the centerline generator and any
stage with a ``cl.*`` port on ``N_max`` points, every other stage on ``max_gates`` gate
slots (``Layout.stride``); the anchors are ``[E * A]`` (``A``: the anchors producer's
``capacity()["gates"]``).
"""
from __future__ import annotations
from __future__ import annotations

from ..plugin import registry as _default_registry
from ._allocate import _LIVE_RESULTS, _check_overlap, _is_partial, _offset_seeds, _register_result
from ._compile import _bind, _build
from ._validate import PlanError, _check_capacity, _check_seeds, _check_spec_shape, _check_topology
from .spec import PipelineSpec

__all__ = ["PlanError", "build"]


def build(spec: PipelineSpec, *, registry=None, seeds=None, out=None, stream=None,
          prepare: bool = True):
    """Plan, allocate and bind ``spec``; return its :class:`~track_gen.pipeline.Program`.

    The generator (the first stage) is resolved through ``registry`` exactly as the
    facades resolve ``config.generator``: a centerline generator (``kind="generator"``)
    with the config :func:`track_gen.pipeline.legacy.generator_config` derives from the
    spec, a gate generator (``kind="gate_generator"``) with
    :func:`track_gen.pipeline.legacy.gate_generator_config`. The open-kind stages
    (``relax`` / ``width`` / ``elevation`` / ``validity`` / ``order`` / ``stations``) are
    resolved through ``registry`` too (the class is captured at build: later registry
    edits never change a built Program); the others come from TrackGen's built-in
    catalogue. ``spec.batch.max_gates`` selects the result: a ``Track`` (``None``) or a
    ``GateSequence``.

    Args:
        spec: The :class:`PipelineSpec`.
        registry: The plugin registry (default ``track_gen.plugin.registry``).
        seeds: A ``SeedState``, or anything ``SeedState`` accepts (``None``, an int, an
            ``[E]`` int32 ``wp.array``, a ``PerEnvSeededRNG``).
        out: Optional pre-allocated ``Track`` (``GateSequence``) to write into (every
            field checked; ``generation`` and ``fail_mask`` may be ``None``).
        stream: Optional default ``wp.Stream`` of the Program.
        prepare: Run the warm-up generation (:meth:`Program.prepare`) before returning
            (otherwise the first :meth:`Program.run` does).

    Raises:
        PlanError: an invalid spec (see :doc:`/how-it-works/pipeline-stages`), incl.
            an unknown relax / width / elevation / validity / order / stations name
            (the registry's message) and a HOST stage under
            ``PipelineSpec.require_caller_capturable``.
        ValueError: invalid params (the stage's own message), an unknown generator (the
            registry's message), an ``out=`` or ``seeds`` mismatch.
        TypeError: params or ``seeds`` of the wrong type.
        track_gen.plugin.PluginLoadError: a stage named explicitly is provided by a
            quarantined plugin.
        track_gen.exec.CaptureError: called inside a capture (before allocating).
    """
    _check_spec_shape(spec)
    _check_seeds(seeds)
    reg = _default_registry if registry is None else registry
    _check_topology(spec, reg)
    binding = _bind(spec, reg)
    return _build(spec, binding=binding, seeds=seeds, out=out, stream=stream,
                  prepare=prepare, registry=reg)


