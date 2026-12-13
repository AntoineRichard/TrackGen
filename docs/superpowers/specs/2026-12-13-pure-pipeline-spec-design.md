# TrackGen 0.4 Config Consolidation — Pure `PipelineSpec` + `presets` (Approach 1)

**Date:** 2026-12-13
**Base branch / commit:** `refactor/0.4-layered-dag` (`f77e807`)
**Target line:** `0.4.0` (breaking public API simplification on top of the 0.4 strict layered DAG)
**Status:** Ready for user approval (builder check complete; all open decisions resolved)

---

## 1. Intent and Why

On top of the 6-layer acyclic DAG landed in `refactor/0.4-layered-dag`, TrackGen still carries **four overlapping configuration surfaces** that violate Single Source of Truth and Locality of Change:

1. **Giant flat config dataclasses (`track_gen/_types/configs.py`, 945 LOC):** `TrackGenConfig` (86 flat fields mixing all 6 generators, 14 XPBD knobs, and 8 Z-profile knobs) and `GateGenConfig` (33 flat fields).
2. **Legacy config-to-pipeline bridge (`track_gen/pipeline/legacy.py`, 467 LOC) + `_FlatParams` reconciliation (`builtin_params.py`, `stages/params.py`, `_binding.py`):** dual `user_config` / `run_config` snapshots, `from_legacy` / `_apply_legacy` / `_check_no_flat_conflict` / `_check_legacy_config`, and `object.__setattr__` mutations bypassing frozen dataclasses.
3. **`CourseConfig` (`track_gen/course.py`, ~450 LOC of config plumbing):** a parallel 0.x monolithic dataclass duplicating `Course.track(...)` / `Course.gates(...)` + `tools.*` component composition.
4. **0.1-era `GeneratorSpec` plugin ABI (`track_gen/plugin/_specs.py`):** a legacy non-`Stage` callback contract (`alloc_scratch(config)`, `generate(seeds, config, ...)`) whose only reason to synthesize a `TrackGenConfig` during `PipelineSpec` binding is backward compatibility with 0.1 plugins.

Meanwhile, **every built-in generator and built-in stage already executes purely on typed `Params` (`Stage.build(b, p)`)**, and `presets.track(...)` / `presets.gates(...)` + `Course.track(...)` / `Course.gates(...)` already construct `PipelineSpec` and `Course` directly without touching any flat config.

The goal of this pass is to converge TrackGen 0.4 onto **one canonical configuration surface**: frozen, JSON-serializable **`PipelineSpec`** (constructed ergonomically via `presets.track(...)` / `presets.gates(...)`), **`Stage`** as the sole generator and pipeline-stage plugin API, and **`Course` / `Course.track()` / `Course.gates()`** for course composition — deleting ~2,500+ LOC of flat-config, legacy-bridge, and `CourseConfig` plumbing while keeping 100% numerical parity and 100% green tests (including docs/snippets and CUDA).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Single configuration surface (`PipelineSpec` + `presets`):**
   - Delete `TrackGenConfig`, `GateGenConfig`, and `track_gen/_types/configs.py`.
   - Delete `CourseConfig`, `Course.from_config(...)`, `Course(CourseConfig)`, and all `_cfg` branches in `track_gen/course.py`.
   - Delete `track_gen/pipeline/legacy.py` (`to_pipeline_spec`, `to_gate_pipeline_spec`, `generator_config`, `gate_generator_config`, `_scratch_view`) and remove `legacy` from `track_gen.pipeline.__all__`.
   - Delete `_FlatParams`, `Params.from_legacy()`, `_apply_legacy()`, `_check_no_flat_conflict()`, `_check_legacy_config()`, `_snapshot_config()`, and all `object.__setattr__` mutations on frozen dataclasses.
2. **Unified `Stage` plugin API (retire `GeneratorSpec`, keep `API_VERSION = 1`):**
   - Delete `track_gen/plugin/_specs.py` (`GeneratorSpec`) and remove `GeneratorSpec` from `track_gen.plugin.__all__`.
   - Remove all non-`Stage` branches in `plugin/_registry.py`, `pipeline/_binding.py`, `pipeline/_validate.py`, `testing/conformance.py`, and `testing/trace.py`.
   - Keep `track_gen.plugin.API_VERSION = 1` and `Stage.api_version = 1` (pre-1.0: zero churn for existing `Stage` plugins).
3. **Clean `TrackGenerator` / `GateGenerator` facades & `Course`:**
   - `TrackGenerator(spec: PipelineSpec, ...)` and `GateGenerator(spec: PipelineSpec, ...)` accept **only** a `PipelineSpec` (track vs gate validated by `BatchSpec.max_gates`).
   - Replace `.config` with `.spec` (returning the frozen `PipelineSpec`) on `TrackGenerator` and `GateGenerator`.
   - Delete `TrackGenerator._scratch` and move `track_gen/pipeline/_legacy_inflate.py` out of shipped `track_gen/` into `tests/_reference_generators/_legacy_inflate.py` so PR9 parity tests remain intact without shipping dead inflation code.
4. **Top-level ergonomics without breaking lazy-import invariants:**
   - Keep `import track_gen` 100% free of `track_gen.plugin`, `track_gen.pipeline`, `torch`, `scipy`, and generator modules (`tests/test_public_api.py`).
   - Expose lazy `track_gen.presets` (via module `__getattr__` in `track_gen/__init__.py`, backed by `track_gen.pipeline.presets`) so callers can write `tg.TrackGenerator(tg.presets.track(num_envs=8, device="cuda"))` directly from `import track_gen as tg` in addition to `from track_gen.pipeline import presets`.
5. **Preserve 100% numerical parity & strict layered DAG:**
   - Zero changes to Warp kernel math or launch sequences; default `presets.track(...)` and `presets.gates(...)` outputs remain byte-identical on CPU and CUDA.
   - `tests/test_architecture_dag.py` stays 100% green and enforces that deleted legacy modules/symbols never return.
6. **Full repository & documentation migration (zero skipped suites):**
   - Update `track_gen/testing/` (`conformance.py`, `components.py`, `capture.py`, `trace.py`), `tests/_oracle/config.py`, all ~111 test files, `benchmarks/`, `viz/`, `README.md`, public docstrings, `docs/_ext/trackgen_public_modules.py`, `docs/_tools/nitpick_allowlist.txt`, and all active `.rst` docs / tutorials (`docs/contributing/writing-a-generator.rst`, `docs/configuration/reference.rst`, etc.) so `test_doc_snippets.py` and `test_generator_docs.py` stay 100% green on both CPU and CUDA.

### Non-Goals (Scheduled for Subsequent Pass — Part 2)
- **Repulsive graph shrinkage** (~45,550 nodes → <4k nodes in `repulsive_parallel_proposals.py`).
- **Deleting unused `rng_kernels.py` (1,642 LOC)** / simplifying `PerEnvSeededRNG` (stays intact in this pass; `seeds=` and `rng=` keep working identically).
- **Unifying `warp_width.py` / `warp_gate.py` duplicated kernels** or making `stages/commit.py`'s 107 MB hold buffer lazy.
- **Fixing `_clearance_margin_k`'s NaN `wp.clamp`** (scheduled in Part 2 with solver/correctness cleanup).
- **Moving `track_gen/_experimental/`** out of `track_gen/`.

### Anti-Goals
- **No zombie shims:** Do NOT keep deprecated `TrackGenConfig`, `GateGenConfig`, `CourseConfig`, `GeneratorSpec`, `.config` aliases, or `pipeline.legacy` forwarding stubs.
- **No silent behavioral drift:** Default parameter values, validation rules on typed `Params`, fail-bit semantics, and CUDA graph capture safety MUST stay identical.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **1 — Pure `PipelineSpec` + `presets` (Delete flat configs & `CourseConfig`)** | Make `PipelineSpec` (via `presets.track()` / `presets.gates()`) the single configuration object; delete `TrackGenConfig`, `GateGenConfig`, `CourseConfig`, `pipeline/legacy.py`, `_FlatParams`, `from_legacy`, and `GeneratorSpec`. | Breaking API change for flat-config callers, ~111 test files, and ~34 `.rst` doc pages, but achieves a true single source of truth, deletes ~2,500+ LOC of bridge/duplication debt, and removes all `object.__setattr__` hacks. | **Selected** |
| **2 — Slim ~12-field `TrackGenConfig` / `GateGenConfig` wrappers over `presets`** | Keep thin dataclasses mirroring `presets.track()` / `presets.gates()` kwargs and delete only the ~70 per-generator/stage flat fields + `legacy.py`. | Familiar dataclass surface for Hydra/IsaacLab callers, but keeps two parallel parameter signatures (`presets.*` + `*GenConfig`) forever. | Rejected |

---

## 4. Detailed Architecture & API Design

### 4.1 `track_gen/_types/` (L0)
- **Delete:** `track_gen/_types/configs.py` (`TrackGenConfig`, `GateGenConfig`).
- **Keep:** `layout.py` (`Layout`), `runtime.py` (`_init`, `_sync`, `_check_arr`, `_is_attr_key`, `_outside_track_gen_stacklevel`).
- **Delete from `runtime.py`:** `_snapshot_config` (only existed to shallow-clone and mutate frozen `TrackGenConfig`/`GateGenConfig` via `object.__setattr__`).
- `track_gen/_types/__init__.py` exports `["Layout"]` (plus internal helpers from `runtime.py`).

### 4.2 `track_gen/plugin/` (L2a) — `Stage`-Only Plugin Contract
- **Delete:** `track_gen/plugin/_specs.py` (`GeneratorSpec`).
- **`track_gen/plugin/__init__.py`:** Remove `GeneratorSpec` from imports and `__all__`. Keep `API_VERSION = 1` and `Stage.api_version = 1`.
- **`track_gen/plugin/params.py`:**
  - Remove `Params.from_legacy(cls, cfg)` and remove `cfg` from `_coerce(cls, value, *, what)`.
  - Remove `"from_legacy"` from `_RESERVED` (`{"validate", "to_dict", "from_dict", "replace", "schema", "fields", "describe"}`).
  - `_coerce(cls, value, *, what)` simplifies to: `None` → `cls()`, `isinstance(value, cls)` → `value`, `Mapping` → `cls(**value)` (with unknown-key check).
  - Keep float32 bound checking (`_f32`, `_out_of_range`, `_check_values`) and lenient scalar coercion (`_as_float`, `_as_int`) intact on `builtin_params.py` / `stages/params.py` for JSON/YAML round-tripping.
- **`track_gen/plugin/_registry.py`:**
  - `Registry.add(cls, ...)` accepts **only** `Stage` subclasses across all open kinds (`"generator"`, `"gate_generator"`, `"relax"`, `"width"`, `"elevation"`, `"validity"`, `"order"`, `"stations"`). Passing a non-`Stage` raises `TypeError`.
  - `_params_class(spec)` simplifies to `spec.Params`.
  - `SpecInfo` drops all non-`Stage` fallback branches (`capturable` always comes from `spec.capture_class(...) != CaptureClass.HOST`).

### 4.3 `track_gen/_kernels/` (L2c)
- **`builtin_params.py`:**
  - Delete `_FlatParams` and its methods (`from_legacy`, `_apply_legacy`, `_check_no_flat_conflict`, `_check_legacy_config`, `_norm`).
  - All 11 built-in generator Params classes inherit directly from `Params` (preserving every field name, default, `lo`/`hi`, `doc`, `validate(layout)`, `_instance_bounds()`, `_plan_hints()`, and `__post_init__` scalar coercion).
  - *(Builder/Architect call)* With `_check_legacy_config` deleted, `Repulsive.capacity()` governs raw capacity directly (`repulsive_stages[-1]`); callers passing `presets.track(generator="repulsive", generator_params={"repulsive_stages": (16, 32, 64)})` no longer need to pass a redundant `num_points=64`.
  - Keep `_DOMAIN_SCALE_REF = 4.9029` (Ruling 2) and `_as_float` / `_as_int` coercion helpers.
- **`warp_gate.py`:**
  - Replace `GateGenConfig` parameters on standalone kernel wrappers:
    - `alloc_gate_sequence(layout: Layout) -> GateSequence`
    - `finalize_gate_sequence(gates: GateSequence, *, min_gates: int = 4, gate_radius: float = 0.025, gate_width: float = 0.0, gate_align: str = "yaw_only", z_valid_grade: float = 0.0, fallbacks=None, ctx=None, fail=None)` (reads `G = gates.layout.stride` directly from `gates.layout`).

### 4.4 `track_gen/stages/` (L3)
- **`stages/params.py`:**
  - Delete `_StageFlatParams` and every `from_legacy` classmethod across all stage Params classes.
  - All stage Params classes inherit directly from `Params`, preserving every field name, default, dynamic/static marker, `lo`/`hi`, and `validate(layout)` rule.

### 4.5 `track_gen/pipeline/` (L4a)
- **Delete:** `track_gen/pipeline/legacy.py` and remove `"legacy"` from `track_gen/pipeline/__init__.py`.
- **Move out of shipped `track_gen/`:** Move `track_gen/pipeline/_legacy_inflate.py` to `tests/_reference_generators/_legacy_inflate.py` (using `tests/_oracle/config.py`'s standalone `OracleConfig` for PR9 parity tests).
- **Simplify `track_gen/pipeline/_binding.py`:**
  - Replace `bind_generator(kind, config, *, registry)` with **`bind_generator(spec: PipelineSpec, *, registry)`**:
    - Reads the generator `StageRef` at `spec._generator_index()` and batch geometry directly from `spec.batch` (`num_envs`, `n_max`, `max_gates`, `device`, `scale`).
    - Resolves `cls = registry.get(ref.kind, ref.name)` (guaranteed to be a `Stage` subclass).
    - Coerces and validates `params = _coerce(cls.Params, ref.params, what=...)`, runs `params.validate(layout)` and `_check_values(params)`.
    - Computes `capture = cls.capture_class(_static_view(params))`, `capacity`, and `(writes, provides) = _declared_of(cls, params)`.
    - Returns a lean `GeneratorBinding` with **zero** `user_config`, **zero** `run_config`, **zero** `_snapshot_config`, and **zero** `object.__setattr__`.
  - Delete legacy non-`Stage` branches from `_GeneratorSlot` (stage 0 is ALWAYS a `Stage` generator: `_StageGenerator` for centerline generators, `cls` directly for anchor gate generators).
- **`track_gen/pipeline/_compile.py` & `_validate.py`:**
  - `_bind(spec, registry)` calls `bind_generator(spec, registry=registry)` directly.
- **`track_gen/pipeline/presets.py`:**
  - Remains the primary ergonomic spec factory (`presets.track(...)`, `presets.gates(...)`); keep `num_envs` and `device` keyword-only required as today so existing preset contract tests stay intact.
  - Clean docstrings and error messages to drop references to `TrackGenConfig`, `GateGenConfig`, and `legacy`.

### 4.6 `track_gen/_facades/`, `track_gen/course.py`, & `track_gen/__init__.py` (L5)
- **`TrackGenerator` (`_facades/track_generator.py`):**
  - `__init__(self, spec: PipelineSpec, rng=None, *, seeds=None, stream=None, out=None)` accepts **only** a track `PipelineSpec` (`BatchSpec.max_gates is None`); passing anything else raises `TypeError`, passing a gate spec raises `ValueError`.
  - Expose `gen.spec -> PipelineSpec` and remove `gen.config`, `self._config`, `self._user_config`, and `self._scratch`.
- **`GateGenerator` (`_facades/gate_generator.py`):**
  - `__init__(self, spec: PipelineSpec, rng=None, *, seeds=None, stream=None, out=None)` accepts **only** a gate `PipelineSpec` (`BatchSpec.max_gates is not None`).
  - Expose `gen.spec -> PipelineSpec` and remove `gen.config`, `self._config`, `self._user_config`, and `self._generator_config`.
- **`Course` (`track_gen/course.py`):**
  - Delete `CourseConfig`, `Course.from_config()`, `Course(CourseConfig)`, `_init_from_config()`, `_components_for()`, `Course._cfg`, `Course.config`, and all `self._cfg` branches in `_needs_boxes`, `_validate_bind_args`, `bind`, etc.
  - `Course.__init__(self, generator, components=(), *, stream=None, prepare=True)` takes ONLY a producer (`TrackGenerator`, `GateGenerator`, `Program`, or custom `Producer`) + `components`.
  - `Course.track(source, ...)` and `Course.gates(source, ...)` accept a `PipelineSpec`, `TrackGenerator`/`GateGenerator`, or `Program`.
  - `__all__ = ["Course", "StepResult"]`.
- **`track_gen/__init__.py`:**
  - Remove `TrackGenConfig` and `GateGenConfig` from imports and `__all__`.
  - *(Architect call)* Expose lazy `track_gen.presets` via module `__getattr__` (added to `__all__` and backed by `importlib.import_module(".pipeline.presets", __name__)`), preserving `import track_gen` free of `plugin`, `pipeline`, `torch`, `scipy`, and generator modules.

### 4.7 `track_gen/testing/` (L6 Conformance Kit)
- **`testing/conformance.py`:**
  - Remove all legacy `GeneratorSpec` code paths (`legacy_host`, non-`Stage` fallbacks, `TrackGenConfig`/`GateGenConfig` construction).
  - *(Architect call)* Rename `check_generator` / `check_gate_generator`'s `config=` parameter to **`preset_kwargs=`** (mapping forwarded strictly to `presets.track(...)` / `presets.gates(...)`, e.g., `preset_kwargs={"num_points": 64}`; generator-specific knobs go in `params=`). Build generators directly via `presets.track(...)` / `presets.gates(...)`.
- **`testing/capture.py`:**
  - Update `assert_caller_capturable(producer, ...)` to read `producer.spec` (`type(producer)(producer.spec, rng)`) instead of `producer.config`.
- **`testing/components.py`:**
  - Remove `TrackGenConfig` and `GateGenConfig` branches in `_make_producer`; accept `"track"`, `"gates"`, a `PipelineSpec`, or a `Producer` callable.
- **`testing/trace.py`:**
  - Remove `GeneratorSpec` from `_immutable_types()`.

### 4.8 Tests, Oracle, Benchmarks, Viz, and Full Docs Rewrite
- **`tests/_oracle/config.py`:** Make `OracleConfig` a standalone frozen dataclass carrying the fields the PyTorch oracle needs (no longer subclassing `TrackGenConfig`).
- **`tests/_reference_generators/`:** Host `_legacy_inflate.py` cleanly for PR9 parity tests using `OracleConfig`.
- **Tests (~111 files):**
  - Remove tests exclusively covering deleted legacy surfaces (`TrackGenConfig` flat-field conflicts, `CourseConfig` validation, `GeneratorSpec` legacy ABI, `legacy.to_pipeline_spec` / `legacy.to_gate_pipeline_spec`).
  - Migrate all behavioral, numerical, capture, conformance, utility, and course tests to `presets.track(...)` / `presets.gates(...)` / `PipelineSpec` / `Course.track(...)` / `Course.gates(...)` / `Stage` with zero loss of behavioral coverage.
  - Update `tests/test_public_api.py` for the cleaner `track_gen.__all__` (verifying `import track_gen` stays lazy and `tg.presets` loads lazily).
  - Update `tests/test_architecture_dag.py` to:
    - Update `LOCAL_IMPORT_ALLOWLIST` and `DYNAMIC_IMPORT_ALLOWLIST` (`track_gen/__init__.py` for lazy `presets`),
    - Assert `track_gen/_types/configs.py`, `track_gen/pipeline/legacy.py`, `track_gen/pipeline/_legacy_inflate.py`, and `track_gen/plugin/_specs.py` do not exist, and zero AST references to `TrackGenConfig`, `GateGenConfig`, `CourseConfig`, or `GeneratorSpec` remain inside `track_gen/`.
- **Docs, README, docstrings, benchmarks & viz:**
  - Rewrite `README.md`, public docstrings, `docs/_ext/trackgen_public_modules.py` (drop `track_gen.pipeline.legacy`), `docs/_tools/nitpick_allowlist.txt`, `docs/contributing/writing-a-generator.rst` (migrate `acme.wobbly` / `acme.star` tutorials to `Stage`), `docs/configuration/reference.rst`, and all active `.rst` pages to `PipelineSpec` / `presets` / `Course.track` / `Course.gates` / `Stage` so `tests/test_doc_snippets.py` and `tests/test_generator_docs.py` pass 100%.
  - Update `benchmarks/` and `viz/` scripts to `presets.track(...)` / `presets.gates(...)` / `Course.track(...)` / `Course.gates(...)`.

---

## 5. Verification Strategy

1. **AST Architecture Gate:** `tests/test_architecture_dag.py` passes with 0 cycles, 0 layer violations, tightened allowlists, and assertions that all deleted legacy modules/symbols stay gone.
2. **Full Local CPU Test Suite:** Every non-CUDA test passes on CPU — including `tests/test_public_api.py`, `tests/test_doc_snippets.py`, `tests/test_generator_docs.py`, `tests/test_conformance.py`, `tests/test_course_*`, `tests/test_pipeline_*`, `tests/test_repulsive_*`, `tests/test_stage_plugins.py`, `tests/test_gate_*`, and `tests/test_no_host_sync.py`.
3. **Full DGX Spark CUDA Test Suite (`NVIDIA GB10`):** Sync to `spark-home:~/claude-scratch/trackgen-0.4-layered-dag` and run the entire `@pytest.mark.cuda` suite (including CUDA doc snippets, capture, conformance, and course composition tests) with 0 failures.
4. **Byte-Exact Output Verification:** Confirm default `presets.track()` and `presets.gates()` outputs for every built-in generator remain bit-identical to the pre-refactor `f77e807` baseline.

---

## 6. What's Left to the Builder

- Exact task sequencing and commit boundaries across core library deletion/refactoring, test migration (~111 files), and documentation/snippet migration (~34 `.rst` files + `README.md`).
- Helper fixtures inside `tests/` for concise `presets.track(...)` / `presets.gates(...)` calls where tests repeat parameter sets.
- Exact wording of updated error messages that previously mentioned `TrackGenConfig`, `GateGenConfig`, `CourseConfig`, or `GeneratorSpec`.
