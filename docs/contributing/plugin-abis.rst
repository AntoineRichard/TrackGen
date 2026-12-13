.. _plugin-abis:

Plugin ABI and execution rules
==============================

Every TrackGen plugin — track generator (``kind="generator"``), gate generator
(``kind="gate_generator"``), or pipeline stage (``"relax"``, ``"width"``,
``"elevation"``, ``"validity"``, ``"order"``, ``"stations"``) — is a
:class:`~track_gen.plugin.Stage` subclass registered through ``register(reg)`` under
plugin API version 1 (:data:`track_gen.plugin.API_VERSION`). All plugins share one
registry, one entry-point group (``track_gen.plugins``) and one conformance kit
(:ref:`testing-a-plugin`).

See :ref:`writing-a-generator`, :ref:`writing-a-gate-generator` and
:ref:`writing-a-stage` for complete examples, and :ref:`generator-stage-contract` /
:ref:`stage-contracts` for the full port and channel contracts.

.. _generator-streams:

Streams and launch contexts
---------------------------

The ``enqueue(ctx)`` closure returned by :meth:`~track_gen.plugin.Stage.build` receives a
:class:`~track_gen.exec.LaunchContext` (one device, one stream) and must emit every
launch, copy and fill through ``ctx``: ``ctx.launch``, ``ctx.copy``, ``ctx.fill`` or the
public :mod:`track_gen.ops` functions. The context selects the call's stream, including a
caller's capturing stream. Direct launches on Warp's current stream or calls to
``wp.array.assign()`` / ``zero_()`` / ``fill_()`` violate this contract and fail the
conformance kit's ``hot_path.stream`` and ``capture.caller`` checks.

.. _generator-capture-opt-out:

Opting out of capture: ``CaptureClass.HOST``
--------------------------------------------

A stage that needs host-side control flow (readbacks that branch on generated data,
external Python solvers or host preprocessing) declares
``capture = CaptureClass.HOST`` and reaches the host through ``ctx.host()`` and
``b.host_buffer(...)`` (:ref:`stage-host`).

``TrackGenerator`` and ``GateGenerator`` run a ``HOST`` stage **eagerly** on every call,
on CUDA too, as its own segment of the pipeline, and replay every capturable segment from
a graph (:ref:`cuda-graph-host`). This is a supported path, not a fallback for a broken
stage. A caller cannot record a pipeline containing ``HOST`` stages into a CUDA graph
(``NotCapturableError``), and ``PipelineSpec(..., require_caller_capturable=True)``
refuses it at build time with a ``PlanError`` naming the ``HOST`` stages. Hard rules 1
(pure Warp, no torch) and 4 (fixed-shape buffers allocated in ``build``) still apply, and
the conformance kit verifies that every host readback goes through ``ctx.host()`` rather
than a direct ``.numpy()`` or ``wp.synchronize*()`` call (:ref:`kit-host-checks`).

Before opting out, see how ``repulsive`` keeps an iterative growth loop recordable: its
coarse-to-fine stage transitions, resample cadence and stall-check cadence form a fixed
schedule precomputed on the host from its ``Params`` alone; the readback-driven early
exit became a per-env freeze on device (each env stops changing once it converges, and
every kernel skips a frozen env); and its growth loop is a ``ctx.bounded_loop`` over that
freeze (a ``BOUNDED`` Stage, :ref:`stage-bounded`). Determinism still applies, with a
caveat for chaotic per-iteration methods: a generator that accumulates CUDA gradients
with ``atomic_add`` can be only *statistically* reproducible on CUDA, since the float
summation order varies. ``repulsive`` avoids it with hand-written analytic adjoints (a
per-vertex gather, no atomics), so it stays byte-identical run to run on CPU and CUDA;
``track_gen/_kernels/warp_generate_repulsive.py``'s module docstring has the full account.

When your code runs
-------------------

``Stage.build(b, params)`` runs once, when ``TrackGenerator`` / ``GateGenerator`` (or
:func:`track_gen.pipeline.build`) constructs the :class:`~track_gen.pipeline.Program`.
All output buffers, scratch buffers, parameter arrays and salts are bound there.

The returned ``enqueue(ctx)`` runs once, eagerly, during construction (the warm-up pass
that compiles and loads every kernel). After that, for a ``STATIC`` or ``BOUNDED`` stage,
it runs once per eager call (``cpu``) and once per recording: into the generator's own
graph on the first ``cuda`` call, or into a caller's graph when ``generate()`` is called
inside the caller's :term:`capture`. Replays do not run Python at all, so host scalars
and Python state freeze at record time. A ``HOST`` stage's ``enqueue(ctx)`` runs once per
call instead (every other segment still replays from a graph), and raises
``NotCapturableError`` under a caller's capture. :ref:`cuda-graph-masked-regeneration`
and :ref:`cuda-graph-warm-up` describe the execution model.

Public geometric operations
---------------------------

Use :ref:`generator-ops` to fill arrays, sample points, sort anchors, resample loops,
compute turning and detect proper self-crossings. Operations take ``ctx`` first and
write preallocated buffers. :ref:`reference-ops` lists signatures and scratch storage;
:ref:`reference-plugin` specifies registration, loading and schema APIs.
