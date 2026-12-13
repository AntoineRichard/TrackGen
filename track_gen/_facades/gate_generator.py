"""Top-level facade for native batched gate sequence generation.

``GateGenerator`` mirrors the fixed-batch contract of ``TrackGenerator``: construction
plans and allocates a gate :class:`track_gen.pipeline.Program` once (and runs one real
eager generation), while each generation refreshes the per-env effective seeds (rng
seeds + epoch) and writes into the same ``GateSequence`` instance every call. The
Program is built from a gate :class:`~track_gen.pipeline.PipelineSpec` (e.g.
:func:`track_gen.presets.gates`: generator's anchors -> order -> [normalize] ->
sphere relax -> [arc length -> elevation] -> lift -> tangents -> frames ->
validity).

Execution follows :class:`track_gen.exec.GraphRunner`, exactly like ``TrackGenerator``:
record into a caller's capture, self-graph replay on CUDA, eager on CPU. Seeding too:
``seeds`` (a :class:`track_gen.seeds.SeedState`) binds the rng's seeds by pointer and
owns a device-side epoch that ``generate(advance=True, mask=...)`` advances.
"""

import numbers
import types
from typing import TYPE_CHECKING

import warp as wp

from ..exec.context import LaunchContext
from ..exec.runner import _check_default_stream, ensure_not_capturing
from ..seeds import SeedState, _is_rng
# isinstance checks use this alias: tests monkeypatch the module's SeedState name.
from ..seeds import SeedState as _SeedStateType
from ..results import GateSequence

if TYPE_CHECKING:  # pragma: no cover - track_gen.plugin stays lazy at import time
    from ..pipeline.spec import PipelineSpec
    from ..plugin.params import ParamTable

__all__ = ["GateGenerator", "GateSequence"]


class GateGenerator:
    """Facade for fixed-batch native gate sequence generation.

    Mirrors the fixed-batch contract of :class:`~track_gen.TrackGenerator`: construction
    plans a gate :class:`track_gen.pipeline.Program` and allocates its output and
    scratch buffers once, and every generation refreshes the per-env seed buffer then
    writes results into the same :class:`~track_gen.results.GateSequence` instance (stable
    ``.ptr`` pointers). Use ``GateSequence.clone()`` when an independent snapshot is
    needed.

    Construction runs one real eager generation (warm-up), so it must happen outside any
    CUDA graph capture. Afterwards ``generate()`` / :meth:`enqueue` can be recorded into a
    caller's CUDA graph; outside a capture ``generate()`` replays the generator's own graph
    (:attr:`graph`) on CUDA. A pipeline with HOST stages (``capturable=False`` /
    ``CaptureClass.HOST``) runs them eagerly every call and replays the rest from
    per-segment graphs on CUDA (and refuses to be recorded). On the Warp ``cpu`` device
    the pipeline runs eagerly.

    Per-env seeding lives in :attr:`seeds` (a :class:`~track_gen.seeds.SeedState`:
    the rng's seeds bound by pointer plus a device-side epoch); ``generate(advance=True,
    mask=...)`` advances the epoch on device to regenerate selected envs, and
    ``GateSequence.generation`` reports the epoch each env was built at.

    ``GateGenerator(spec)`` runs any gate ``track_gen.pipeline.PipelineSpec`` (e.g.
    :func:`track_gen.pipeline.presets.gates`, also with a track generator's stations);
    :attr:`program` is the built pipeline.
    """

    def __init__(self, spec: "PipelineSpec", rng=None, *, seeds=None,
                 stream: "wp.Stream | None" = None,
                 out: "GateSequence | None" = None) -> None:
        """
        Args:
            spec: A gate :class:`track_gen.pipeline.PipelineSpec` (``BatchSpec.max_gates``
                set, e.g. from :func:`track_gen.presets.gates` or hand-built).
            rng: Optional ``PerEnvSeededRNG`` with one seed per configured env, on the
                generator's device.
            seeds: Instead of ``rng``: anything :class:`~track_gen.seeds.SeedState`
                accepts (an int base seed, an ``[E]`` int32 ``wp.array`` bound by
                pointer, a ``PerEnvSeededRNG``) or a ``SeedState``.
            stream: optional default ``wp.Stream`` for calls that pass no ``stream=``
                and run outside an ambient ``LaunchContext`` scope (see
                :mod:`track_gen.exec`).
            out: optional caller-owned ``GateSequence`` (or ``GateSequence.view(e0, e1)``)
                the pipeline writes into in place.

        Raises:
            ValueError: if both ``rng`` and ``seeds`` are given; if ``spec`` is a track
                pipeline (``max_gates`` unset); if ``rng`` env count or device mismatches
                ``spec.batch``; if generator or stage params fail validation.
            TypeError: if ``spec`` is not a :class:`~track_gen.pipeline.PipelineSpec`.
            track_gen.pipeline.PlanError: an invalid ``PipelineSpec``.
            track_gen.exec.CaptureError: if the resolved stream or Warp's current
                stream is capturing.
        """
        if rng is not None and seeds is not None:
            raise ValueError("pass rng= or seeds=, not both")
        from ..pipeline import planner as _planner
        from ..pipeline.spec import PipelineSpec
        from ..plugin import registry

        if not isinstance(spec, PipelineSpec):
            raise TypeError(
                f"GateGenerator expects a track_gen.pipeline.PipelineSpec, "
                f"got {type(spec).__name__}"
            )
        if spec.batch.max_gates is None:
            raise ValueError(
                "GateGenerator runs a gate pipeline (BatchSpec.max_gates "
                "set, e.g. presets.gates); this spec is a track pipeline: "
                "use TrackGenerator"
            )
        if rng is not None and not _is_rng(rng):
            raise TypeError(
                f"rng must be a PerEnvSeededRNG, got {type(rng).__name__}"
            )
        _planner._check_spec_shape(spec)
        _planner._check_topology(spec, registry)
        E = int(spec.batch.num_envs)
        dev = str(spec.batch.device)
        if rng is not None and int(rng.seeds_warp.shape[0]) != E:
            raise ValueError(
                f"rng has {int(rng.seeds_warp.shape[0])} seeds but spec.batch.num_envs="
                f"{E!r}; construct the rng with num_envs={E!r}."
            )

        binding = _planner._bind(spec, registry)
        self._spec = spec
        source = rng if rng is not None else seeds
        self._rng = source if _is_rng(source) else None
        source = _planner._offset_seeds(source, out)

        _check_default_stream(dev, stream)
        ensure_not_capturing(dev, default_stream=stream, label=binding.name)
        seed_state = source if isinstance(source, _SeedStateType) else \
            SeedState(E, dev, source, default_stream=stream)

        program = _planner._build(spec, binding=binding, seeds=seed_state, stream=stream,
                                  prepare=False, owner=self, registry=registry, out=out,
                                  register=False)
        self._program = program
        self._gate_sequence: GateSequence = program.result
        self._seed_buf: wp.array = program.seed
        self._runner = program.runner
        self._seed_state: SeedState = seed_state
        self._capturable = program.capturable
        from ..plugin.params import _new_param_table

        table = program.params
        self._params = _new_param_table({sid: table[sid] for sid in table
                                         if sid == "generator" or len(table[sid])})
        self._inputs = program.inputs
        self._regen_mask: wp.array = program.inputs["regen_mask"]
        self.frame_fallbacks: "wp.array | None" = \
            program._scratch.get("gate_frames", {}).get("fallbacks")
        self._raw_anchors: wp.array = program._channel_or_none("anchors.xy")
        if self._raw_anchors is None:
            self._raw_anchors = program.tap("gates.xy", after="generator")

        program.prepare()
        _planner._register_result(program, program.result)

    # -- properties ---------------------------------------------------------------
    @property
    def spec(self) -> "PipelineSpec":
        """The immutable :class:`~track_gen.pipeline.PipelineSpec` this generator was
        built with. ``GateGenerator(gen.spec, rng)`` builds an identical generator,
        with the construction-time (initial) values of any dynamic parameters. Later
        ``params[...].set(...)`` updates are not reflected here: live values live in
        ``gen.params[stage_id][field]``.
        """
        return self._spec

    @property
    def program(self):
        """The :class:`track_gen.pipeline.Program` this generator runs: its
        taps (:meth:`~track_gen.pipeline.Program.tap`), fail bits and ``on_invalid``."""
        return self._program

    @property
    def params(self) -> "ParamTable":
        """The runtime parameters, keyed by stage id (``"generator"``, plus every pipeline
        stage with a DYNAMIC field). ``params["generator"].params`` is the resolved
        Params instance (``None`` for a legacy gate generator without a Params class).
        The dynamic fields of the built-ins are the generators' shape knobs (``rad``,
        ``handle_clamp_frac``, ``hull_displacement``, the polar, voronoi and checkpoint
        ring knobs), the elevation stages' ``z_min`` / ``z_max`` / ``z_max_step`` /
        ``z_noise_amplitude``, ``width.from_channel``'s ``scale`` / ``lo`` / ``hi`` and
        a ``randomize.uniform`` stage's ``lo`` / ``hi`` (see :ref:`tuning-per-env`);
        every other field is static (``set`` raises ``KeyError``; build a new generator
        to change it). Every stage's resolved params are ``program.params``.
        A field a ``randomize.*`` stage draws is an unlatched array owned by that stage
        (written every generation; ``set`` raises: set the randomizer's ``lo`` /
        ``hi``)."""
        return self._params

    @property
    def num_envs(self) -> int:
        """``E``, the batch size (whether built from a config or a spec)."""
        return int(self._program.layout.num_envs)

    @property
    def device(self) -> str:
        """The Warp device the generator runs on (e.g. ``"cuda:0"``)."""
        return str(self._program.layout.device)

    @property
    def max_gates(self) -> int:
        """``max_gates``, the per-env gate capacity (the ``GateSequence``'s stride)."""
        return int(self._program.layout.stride)

    @property
    def graph(self) -> "wp.Graph | None":
        """The generator's own CUDA graph for plain ``generate()`` (no ``advance``):
        captured on the first such CUDA call made outside any capture, replayed by
        every later one. ``None`` on CPU, for a pipeline with HOST stages, and before
        that first call. ``generate(advance=True, mask=m)`` uses one more cached
        graph per ``(advance, m.ptr)``."""
        return self._runner.graph

    @property
    def rng(self) -> "PerEnvSeededRNG | None":
        """The ``PerEnvSeededRNG`` the generator was built with (``rng=``, or ``seeds=`` a
        ``PerEnvSeededRNG``), else ``None`` (read-only). Its
        ``set_seeds_warp`` rewrites the seeds :attr:`seeds` reads, in place."""
        return self._rng

    @property
    def seeds(self) -> SeedState:
        """The per-env :class:`~track_gen.seeds.SeedState`: the rng's ``seeds_warp``
        bound by pointer (never written by the generator) plus the device-side
        ``epoch`` that ``generate(advance=True, ...)`` advances. Its buffers are baked
        into every recorded graph, so it is fixed for the generator's lifetime. Its
        methods run on the constructor's ``stream=`` when a call passes none."""
        return self._seed_state

    @property
    def inputs(self) -> "types.MappingProxyType":
        """Persistent device inputs (stable pointers, allocated at construction):

        - ``"regen_mask"``: ``[E]`` int32, zero-initialised. Write it from your own
          kernels and pass it as ``generate(advance=True,
          mask=gen.inputs["regen_mask"])``; its pointer never changes, so the
          generator's own CUDA graph for it is captured once.
        - every input a stage declared (``StageBuilder.input``): a latched ``[E]``
          input (snapshotted at the start of a generation), or an UNLATCHED
          ``per="raw"`` input of a centerline generator (``centerline.*`` of
          ``generator/external``, read during the generation: write it on the
          generation's stream, or order the streams with events). :attr:`input_info`
          tells them apart.
        """
        return self._inputs

    @property
    def input_info(self) -> "types.MappingProxyType":
        """``name -> track_gen.pipeline.InputInfo`` of every entry of :attr:`inputs`
        (``program.input_info``): its dtype, ``per`` (``"env"`` /
        ``"raw"``), length, declaring stage, and whether it is latched at the start of a
        generation or read during it."""
        return self._program.input_info

    @property
    def _graph(self) -> "wp.Graph | None":
        """Read-only alias of :attr:`graph` (backward compatibility)."""
        return self._runner.graph

    # -- enqueue body -------------------------------------------------------------
    def _enqueue(self, ctx: LaunchContext, *, advance: bool = False,
                 mask: "wp.array | None" = None) -> None:
        """Emit one whole gate generation on ``ctx``: [epoch advance] -> effective
        seeds -> the pipeline -> ``generation <- epoch``
        (:meth:`track_gen.pipeline.Program.enqueue`).

        The ONLY generation body. Zero allocation and host-sync free; the seed
        prologue is part of it, so a recorded graph reads the live seeds and epochs
        on every replay (and, with ``advance``, advances them on every replay). With
        a ``mask`` the unmasked envs' ``GateSequence`` rows end the generation bit for
        bit as they were (see TrackGenerator._enqueue).
        """
        self._program.enqueue(ctx, advance=advance, mask=mask)

    def _body(self, advance: bool, mask) -> "tuple[object, object]":
        """``(body, self-graph key)`` of one call; validates ``advance``/``mask``
        host-side, before any launch (see TrackGenerator._body)."""
        return self._program._body(advance, mask)

    def _run(self, ctx: "LaunchContext | None" = None) -> None:
        """Backward-compatible alias: run :meth:`_enqueue` on ``ctx`` (default:
        ``LaunchContext.current(device)``, Warp's current stream)."""
        self._enqueue(ctx or LaunchContext.current(self.device))

    # -- public calls -------------------------------------------------------------
    def generate(self, num_or_ids=None, *, stream=None, sync: bool = True,
                 advance: bool = False, mask: "wp.array | None" = None) -> GateSequence:
        """Generate gates for the fixed configured batch.

        ``GateGenerator`` always operates on exactly ``config.num_envs`` environments.
        Passing an integer is accepted only when it matches that batch size. Explicit
        environment-id sequences are rejected because selected-env execution is outside
        the fixed-batch graph-capturable contract.

        Execution (stream resolved per :mod:`track_gen.exec`):

        - inside a capture on the resolved stream: RECORDED into the caller's graph
          (seed refresh included; no sync, no self-capture, no ``wp.capture_launch``);
        - outside a capture on CUDA: replay of :attr:`graph` (captured on the first
          such call) on the resolved stream;
        - on the Warp ``cpu`` device: eager; a pipeline with HOST stages runs them
          eagerly and the rest from per-segment graphs on CUDA.

        Writes results into ``self._gate_sequence`` in place and returns the SAME
        instance every call (stable ``.ptr`` pointers). Use ``GateSequence.clone()``
        to obtain an independent snapshot.

        Determinism and masked regeneration follow :meth:`TrackGenerator.generate`:
        env ``e`` is keyed by ``(seeds.seeds[e], seeds.epoch[e])``; ``advance=True``
        bumps the epochs (of the envs with ``mask[e] != 0``) on device first; the
        fixed-shape pipeline recomputes every env, then the Program's commit restores
        every unmasked env's ``GateSequence`` rows bit for bit (see
        ``track_gen.stages.commit``; a reseed or epoch reset reaches an env at its
        next masked generation, or every env at the next one without a mask).

        Args:
            num_or_ids: Optional. Either ``None`` or the integer batch size. When an
                integer is provided, it must equal ``config.num_envs``. Explicit
                environment-id sequences are not supported.
            stream: optional ``wp.Stream`` (or ``"torch"``) to run on.
            sync: block the host until the generation finished on the resolved stream
                (default ``True``). Never blocks while that stream is capturing, nor
                while torch is capturing in the calling thread. ``sync=False`` returns
                immediately; results are stream-ordered.
            advance: first advance the epoch on device (default ``False``).
            mask: optional ``[E]`` int32 advance mask on the generator's device (read
                on device); requires ``advance=True``; ``None`` advances every env.
                Pass a stable buffer (e.g. ``inputs["regen_mask"]``): each distinct
                pointer captures and caches one more graph of the generator's own.

        Returns:
            ``self._gate_sequence`` — the same :class:`~track_gen.results.GateSequence`
            instance every call (stable pointers); ``GateSequence.generation`` holds the
            per-env epoch it was built at.

        Raises:
            TypeError: if ``num_or_ids`` is not an ``int`` (i.e. an explicit
                environment-id sequence was passed).
            ValueError: if an integer ``num_or_ids`` differs from ``config.num_envs``;
                if ``mask`` is invalid or given without ``advance=True``.
            track_gen.exec.NotCapturableError: recording a pipeline with HOST stages (a
                ``capturable=False`` generator) into a capture (raised before any
                launch, naming them).

        """
        if num_or_ids is not None:
            if isinstance(num_or_ids, bool) or not isinstance(num_or_ids, numbers.Integral):
                raise TypeError(
                    "GateGenerator.generate() does not accept explicit environment ids; "
                    "construct a generator with the desired fixed num_envs instead."
                )
            if int(num_or_ids) != self.num_envs:
                raise ValueError(
                    f"GateGenerator is fixed-batch for {self.num_envs} envs; "
                    f"got num_or_ids={num_or_ids}. Construct a new GateGenerator "
                    f"with num_envs={num_or_ids} instead."
                )
        body, key = self._body(advance, mask)
        self._runner.run(body, stream=stream, sync=sync, key=key)
        return self._gate_sequence

    def enqueue(self, *, stream=None, advance: bool = False,
                mask: "wp.array | None" = None) -> GateSequence:
        """Enqueue one generation without building the generator's own CUDA graph or
        blocking.

        Inside a capture on the resolved stream the generation is recorded into the
        caller's graph; otherwise it runs eagerly on the resolved stream. Never
        captures :attr:`graph`, never host-syncs (a HOST stage's own ``ctx.host()``
        waits on the stream aside; a BOUNDED stage runs its full iteration bound when
        called eagerly on CUDA). ``advance`` / ``mask`` as in :meth:`generate`.

        Returns:
            ``self._gate_sequence`` (results are stream-ordered).

        Raises:
            ValueError: an invalid ``mask`` (see :meth:`generate`).
            track_gen.exec.NotCapturableError: recording a pipeline with HOST stages (a
                ``capturable=False`` generator) into a capture (raised before any
                launch, naming them).
        """
        body, _ = self._body(advance, mask)
        self._runner.run(body, stream=stream, policy="eager")
        return self._gate_sequence
