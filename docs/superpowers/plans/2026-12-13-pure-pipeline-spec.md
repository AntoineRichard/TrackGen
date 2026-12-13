# Pure `PipelineSpec` + `presets` (0.4 Config Consolidation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Converge TrackGen 0.4 onto a single configuration surface (`PipelineSpec` + `presets.track`/`presets.gates`), a single plugin API (`Stage`), and `Course.track`/`Course.gates` by deleting `TrackGenConfig`, `GateGenConfig`, `CourseConfig`, `pipeline/legacy.py`, `_FlatParams`, `Params.from_legacy`, and `GeneratorSpec`, and migrating all callers, tests, benchmarks, viz scripts, and active docs with zero backward-compatibility shims and 100% CPU + CUDA test pass.

**Architecture:** Built on top of the strict 6-layer acyclic DAG (`refactor/0.4-layered-dag`, `f77e807`). Every built-in generator and stage already builds purely from typed `Params` (`Stage.build(b, p)`), so deleting the flat-config bridge (`_types/configs.py`, `pipeline/legacy.py`, `_FlatParams`, dual `user_config`/`run_config` snapshots) collapses `bind_generator` to reading `PipelineSpec` directly, retires the 0.1 `GeneratorSpec` ABI while keeping `plugin.API_VERSION = 1`, moves dead PR9 `_legacy_inflate.py` into `tests/_reference_generators/`, exposes lazy `track_gen.presets` via `__getattr__`, and replaces `.config` with `.spec` on `TrackGenerator` and `GateGenerator`.

**Tech Stack:** Python 3.10+ (3.12 local & DGX Spark), NVIDIA Warp (`warp-lang>=1.18,<2`), NumPy, pytest (CPU local + NVIDIA GB10 CUDA on `spark-home`).

**Spec:** `docs/superpowers/specs/2026-12-13-pure-pipeline-spec-design.md`

## Global Constraints

- Base branch/worktree: `refactor/0.4-layered-dag` in `/Users/antoiner/code/TrackGen/.worktrees/0.4-layered-dag` (HEAD `f77e807`); leave `main` and `v3` untouched.
- Zero backward-compatibility shims: do NOT retain forwarding aliases for `TrackGenConfig`, `GateGenConfig`, `CourseConfig`, `GeneratorSpec`, `.config`, `Params.from_legacy`, or `pipeline.legacy`.
- Keep `track_gen.plugin.API_VERSION = 1` and `Stage.api_version = 1`.
- Preserve `import track_gen` lazy-load invariants (`track_gen.plugin`, `track_gen.pipeline`, `torch`, `scipy`, and `track_gen._kernels.warp_generate*` MUST NOT be imported at `import track_gen` time).
- Preserve strict 6-layer acyclic DAG enforced by `tests/test_architecture_dag.py` (0 subpackage cycles, 0 module SCCs, tight AST local-import and dynamic-import allowlists).
- Zero Warp kernel math or launch-sequence regressions: default `presets.track(...)` and `presets.gates(...)` outputs MUST remain bit-for-bit identical to `f77e807` on CPU and CUDA.
- Full verification must pass on both local CPU (`WARP_CACHE_PATH="$PWD/.superpowers/warp-cache" .venv/bin/pytest`) and DGX Spark NVIDIA GB10 (`spark-home:~/claude-scratch/trackgen-0.4-layered-dag`, `pytest -m cuda -q`), including `test_doc_snippets.py` and `test_generator_docs.py`.

## Review Focus

1. **Lazy `track_gen.presets` vs `import track_gen` isolation:** Accessing `import track_gen` MUST NOT import `track_gen.pipeline` or `track_gen.plugin`, while accessing `track_gen.presets` lazily imports `track_gen.pipeline.presets` and returns the same module object as `from track_gen.pipeline import presets`; unknown attribute access on `track_gen` MUST still raise `AttributeError` (pinned in Task 3, `tests/test_public_api.py`).
2. **Wrong-type / wrong-family construction errors on facades & `Course`:** Passing a dict, `None`, or a gate `PipelineSpec` to `TrackGenerator(...)` (or a track `PipelineSpec` to `GateGenerator(...)`), or passing a non-`Stage` object to `registry.add(...)`, MUST fail fast with clear `TypeError` / `ValueError` before allocating any Warp arrays (pinned in Task 2 & Task 4).
3. **`Repulsive.capacity()` governing `raw` without redundant `num_points=`:** Calling `presets.track(num_envs=2, device="cpu", generator="repulsive", generator_params={"repulsive_stages": (16, 32, 64)})` (leaving `num_points` at its default `256`) MUST succeed cleanly with raw capacity `64`, while `repulsive_stages=()` or non-increasing stages still raise `ValueError` in `RepulsiveParams.validate()` (pinned in Task 4, `tests/test_generate_repulsive.py`).
4. **In-place caller capture & `assert_caller_capturable` on `.spec`:** `assert_caller_capturable(gen, ...)` MUST reconstruct a reference generator via `type(producer)(producer.spec, rng)` (no `.config` fallback) and pass on both CPU and CUDA capture modes (pinned in Task 3 & Task 4).
5. **Runnable doc snippets & plugin tutorial parity:** Every code block in `README.md`, active `.rst` files, and `docs/contributing/writing-a-generator.rst` (`acme.wobbly` / `acme.star` migrated to `Stage`) MUST execute cleanly under `tests/test_doc_snippets.py` and `tests/test_generator_docs.py` with zero references to deleted legacy symbols (pinned in Task 6).

---

### Task 1: Delete Flat Configs, `_FlatParams`, `from_legacy`, and `GeneratorSpec` in L0–L3

**Files:**
- Delete: `track_gen/_types/configs.py`, `track_gen/plugin/_specs.py`
- Move: `track_gen/pipeline/_legacy_inflate.py` → `tests/_reference_generators/_legacy_inflate.py`
- Modify: `track_gen/_types/__init__.py`, `track_gen/_types/runtime.py`
- Modify: `track_gen/plugin/__init__.py`, `track_gen/plugin/params.py`, `track_gen/plugin/_registry.py`, `track_gen/plugin/stage.py`
- Modify: `track_gen/_kernels/builtin_params.py`, `track_gen/_kernels/warp_gate.py`
- Modify: `track_gen/stages/params.py`
- Modify: `tests/_oracle/config.py`, `tests/_reference_generators/__init__.py`

**Interfaces:**
- Consumes: L0–L3 layered DAG at `f77e807`.
- Produces:
  - `track_gen/_types`: exports `["Layout"]` + runtime helpers (`_init`, `_sync`, `_check_arr`, `_is_attr_key`, `_outside_track_gen_stacklevel`); `_snapshot_config`, `TrackGenConfig`, `GateGenConfig` removed.
  - `track_gen/plugin`: `Stage`-only `Registry.add(cls, ...)`, `_coerce(cls, value, *, what)` (no `cfg` arg), `Params` (no `from_legacy`), `API_VERSION = 1`, `GeneratorSpec` removed.
  - `track_gen/_kernels/builtin_params.py`: all 11 generator Params classes inherit directly from `Params` (no `_FlatParams`).
  - `track_gen/_kernels/warp_gate.py`: `alloc_gate_sequence(layout: Layout) -> GateSequence` and `finalize_gate_sequence(gates: GateSequence, *, min_gates: int = 4, gate_radius: float = 0.025, gate_width: float = 0.0, gate_align: str = "yaw_only", z_valid_grade: float = 0.0, fallbacks=None, ctx=None, fail=None) -> None`.
  - `track_gen/stages/params.py`: all stage Params classes inherit directly from `Params` (no `_StageFlatParams`, no `from_legacy`).
  - `tests/_oracle/config.py`: standalone frozen `OracleConfig` dataclass (all fields needed by PyTorch oracle & PR9 reference tests).

- [ ] **Step 1: Delete `track_gen/_types/configs.py` and `track_gen/plugin/_specs.py`, and move `_legacy_inflate.py` into `tests/_reference_generators/`**

Run `git rm track_gen/_types/configs.py track_gen/plugin/_specs.py` and `git mv track_gen/pipeline/_legacy_inflate.py tests/_reference_generators/_legacy_inflate.py`. Update relative imports inside `tests/_reference_generators/_legacy_inflate.py` to absolute `track_gen.*` imports, and make `tests/_oracle/config.py::OracleConfig` a standalone frozen dataclass (with `resolved_spacing` property and the oracle's default fields so `tests/_oracle/` and `tests/_reference_generators/` keep working cleanly).

- [ ] **Step 2: Clean `track_gen/_types/{__init__,runtime}.py`**

Remove `TrackGenConfig`, `GateGenConfig` exports from `_types/__init__.py` and remove `_snapshot_config` from `_types/runtime.py`.

- [ ] **Step 3: Clean `track_gen/plugin/{__init__,params,_registry,stage}.py` to `Stage`-only**

Remove `GeneratorSpec` from `plugin/__init__.py` (`__all__` and docstring). In `plugin/params.py`, remove `Params.from_legacy`, remove `"from_legacy"` from `_RESERVED`, and simplify `_coerce(cls, value, *, what)` (dropping the `cfg=None` parameter). In `plugin/_registry.py`, require `_is_stage(cls)` in `Registry.add` (raise `TypeError` otherwise), simplify `_params_class(spec)` to `spec.Params`, and drop non-`Stage` fallback branches in `SpecInfo` / `describe`.

- [ ] **Step 4: Clean `track_gen/_kernels/builtin_params.py`, `track_gen/_kernels/warp_gate.py`, and `track_gen/stages/params.py`**

Remove `_FlatParams` (and `_norm`, `from_legacy`, `_apply_legacy`, `_check_no_flat_conflict`, `_check_legacy_config`) from `builtin_params.py`, making all 11 generator Params classes inherit directly from `Params` while keeping `_DOMAIN_SCALE_REF`, `_as_float`, `_as_int`, `validate(layout)`, `_instance_bounds()`, and `_plan_hints()`. Remove `_StageFlatParams` and all `from_legacy` methods from `stages/params.py`. Update `warp_gate.py::alloc_gate_sequence(layout: Layout)` and `finalize_gate_sequence(gates, *, min_gates=4, gate_radius=0.025, gate_width=0.0, gate_align="yaw_only", z_valid_grade=0.0, fallbacks=None, ctx=None, fail=None)`.

- [ ] **Step 5: Smoke-check L0–L3 imports and `plugin` / `ops` unit tests**

Run: `WARP_CACHE_PATH="$PWD/.superpowers/warp-cache" .venv/bin/python -c "import track_gen._types, track_gen.ops, track_gen.exec, track_gen.results, track_gen.plugin, track_gen.stages; print('L0-L3 OK')"`
Expected: `L0-L3 OK` with exit code 0.

- [ ] **Step 6: Commit Task 1**

```bash
git add -A
git commit -m "refactor(types,plugin,stages): delete flat configs, _FlatParams, from_legacy, and GeneratorSpec"
```

---

### Task 2: Delete `pipeline/legacy.py` & `CourseConfig`, Simplify `_binding`, Facades (`.spec`), and Lazy `track_gen.presets` (L4–L5)

**Files:**
- Delete: `track_gen/pipeline/legacy.py`
- Modify: `track_gen/pipeline/__init__.py`, `track_gen/pipeline/_binding.py`, `track_gen/pipeline/_compile.py`, `track_gen/pipeline/_validate.py`, `track_gen/pipeline/presets.py`, `track_gen/pipeline/program.py`
- Modify: `track_gen/_facades/track_generator.py`, `track_gen/_facades/gate_generator.py`
- Modify: `track_gen/course.py`, `track_gen/__init__.py`

**Interfaces:**
- Consumes: Task 1 L0–L3 modules (`Layout`, `Stage`-only `Registry`, `_coerce(cls, value, *, what)`, `Params`).
- Produces:
  - `track_gen/pipeline/_binding.py`: `bind_generator(spec: PipelineSpec, *, registry) -> GeneratorBinding` (no `user_config`, no `run_config`, no `object.__setattr__`; `Stage`-only `_GeneratorSlot`).
  - `TrackGenerator(spec: PipelineSpec, rng=None, *, seeds=None, stream=None, out=None)` with `.spec -> PipelineSpec` (no `.config`, no `._scratch`).
  - `GateGenerator(spec: PipelineSpec, rng=None, *, seeds=None, stream=None, out=None)` with `.spec -> PipelineSpec` (no `.config`).
  - `Course(generator, components=(), *, stream=None, prepare=True)`, `Course.track(source, ...)`, `Course.gates(source, ...)` with `__all__ = ["Course", "StepResult"]` (no `CourseConfig`, no `from_config`, no `Course._cfg`).
  - `track_gen/__init__.py`: removes `TrackGenConfig`/`GateGenConfig`, exposes `"presets"` lazily via `__getattr__` (added to `__all__`).

- [ ] **Step 1: Delete `track_gen/pipeline/legacy.py` and clean `track_gen/pipeline/__init__.py`**

Run `git rm track_gen/pipeline/legacy.py`. Remove `legacy` import and `__all__` entry from `track_gen/pipeline/__init__.py`.

- [ ] **Step 2: Rewrite `track_gen/pipeline/_binding.py` to `bind_generator(spec: PipelineSpec, *, registry)`**

Drop `user_config`, `run_config`, `_FlatParams`, `_with_flat_size`, `_size_erased`, `_snapshot_config`, `object.__setattr__`, and non-`Stage` `_GeneratorSlot` paths. `bind_generator(spec, *, registry)` inspects `ref = spec.stages[spec._generator_index()]` and `spec.batch`, resolves `cls = registry.get(ref.kind, ref.name)`, coerces & validates `params`, computes `capture`, `capacity`, `(writes, provides)`, and builds `_StageGenerator` (for `"generator"`) or binds `cls` directly (for `"gate_generator"`). Update `_compile.py::_bind(spec, registry)` and `_validate.py` accordingly (and drop any `legacy` references in `presets.py`).

- [ ] **Step 3: Simplify `TrackGenerator` and `GateGenerator` facades to `PipelineSpec`-only + `.spec`**

In `track_gen/_facades/track_generator.py` and `gate_generator.py`: accept ONLY `PipelineSpec` (raise `TypeError` for non-`PipelineSpec`, `ValueError` for wrong track/gate family), call `bind_generator(spec, registry=registry)` directly, expose `@property def spec(self) -> PipelineSpec`, and remove `.config`, `._config`, `._user_config`, `._generator_config`, and `._scratch`. Update `__all__` to `["Track", "TrackGenerator"]` and `["GateGenerator", "GateSequence"]`.

- [ ] **Step 4: Delete `CourseConfig` and all `_cfg` branches from `track_gen/course.py`**

Remove `CourseConfig`, `Course.from_config`, `Course(CourseConfig)` handling, `_init_from_config`, `_components_for`, `self._cfg`, `Course.config`, and all `if self._cfg is ...` branches in `_needs_boxes`, `_validate_bind_args`, `bind`, `_built`, and `_gate_width_check`. Update `Course.track` / `Course.gates` to accept `PipelineSpec` / `TrackGenerator` / `GateGenerator` / `Program` only. Set `__all__ = ["Course", "StepResult"]`.

- [ ] **Step 5: Update `track_gen/__init__.py` with lazy `presets` via `__getattr__`**

Remove `TrackGenConfig` and `GateGenConfig` from imports and `__all__`. Add `"presets"` to `__all__` and implement `__getattr__(name)` using `importlib.import_module(".pipeline.presets", __name__)` (raising `AttributeError` for unknown names), keeping `import track_gen` free of `pipeline` and `plugin`.

- [ ] **Step 6: Verify end-to-end smoke of TrackGenerator, GateGenerator, Course, and lazy `track_gen.presets`**

Run:
```bash
WARP_CACHE_PATH="$PWD/.superpowers/warp-cache" .venv/bin/python - <<'EOF'
import sys, track_gen as tg
assert "track_gen.plugin" not in sys.modules
assert "track_gen.pipeline" not in sys.modules
spec = tg.presets.track(num_envs=2, device="cpu")
gen = tg.TrackGenerator(spec)
assert gen.spec is spec
t = gen.generate()
assert t.layout.num_envs == 2
gspec = tg.presets.gates(num_envs=2, device="cpu", gate_width=0.5)
ggen = tg.GateGenerator(gspec)
assert ggen.spec is gspec
c = tg.course.Course.track(gen, checkpoint_spacing=0.5)
c.generate()
print("L4-L5 smoke OK")
EOF
```
Expected: `L4-L5 smoke OK` with exit code 0.

- [ ] **Step 7: Commit Task 2**

```bash
git add -A
git commit -m "refactor(pipeline,facades,course): delete pipeline.legacy and CourseConfig; pure PipelineSpec facades + lazy presets"
```

---

### Task 3: Update `track_gen/testing/` Conformance Kit, `test_public_api.py`, and CI Architecture DAG Gate (L6)

**Files:**
- Modify: `track_gen/testing/conformance.py`, `track_gen/testing/capture.py`, `track_gen/testing/components.py`, `track_gen/testing/trace.py`
- Modify: `tests/test_architecture_dag.py`, `tests/test_public_api.py`, `tests/test_public_api_full.py`

**Interfaces:**
- Consumes: Task 2 `TrackGenerator.spec`, `GateGenerator.spec`, `presets.track`, `presets.gates`, lazy `track_gen.presets`.
- Produces:
  - `check_generator(name, *, params=None, preset_kwargs=None, ...)` & `check_gate_generator(name, *, params=None, preset_kwargs=None, ...)` (`Stage`-only, building via `presets.track`/`presets.gates`).
  - `assert_caller_capturable(producer, ...)` using `producer.spec` (Review Focus #4).
  - `check_component(...)` accepting `"track"`, `"gates"`, `PipelineSpec`, or callable producer.
  - Hardened `tests/test_architecture_dag.py` pinning deletion of legacy modules & symbols and tightened local/dynamic import allowlists.

- [ ] **Step 1: Update `track_gen/testing/{conformance,capture,components,trace}.py`**

- `conformance.py`: delete legacy `GeneratorSpec` code paths (`legacy_host`, non-`Stage` branches), rename `config=` → `preset_kwargs=` on `check_generator` and `check_gate_generator` (forwarded to `presets.track` / `presets.gates`), build test generators via `presets.track(...)` / `presets.gates(...)`.
- `capture.py`: replace `producer.config` with `producer.spec` in `assert_caller_capturable` and its docstrings.
- `components.py`: remove `TrackGenConfig`/`GateGenConfig` branches from `_make_producer` and docstrings.
- `trace.py`: remove `GeneratorSpec` from `_immutable_types()`.

- [ ] **Step 2: Update `tests/test_architecture_dag.py` and `tests/test_public_api*.py`**

- In `tests/test_architecture_dag.py`: tighten `LOCAL_IMPORT_ALLOWLIST` (removing deleted `_legacy` local imports in `_facades/`), add `"track_gen/__init__.py"` to `DYNAMIC_IMPORT_ALLOWLIST` (lazy `presets`), and add `test_legacy_config_surfaces_are_eliminated()` asserting that `track_gen/_types/configs.py`, `track_gen/pipeline/legacy.py`, `track_gen/pipeline/_legacy_inflate.py`, and `track_gen/plugin/_specs.py` do not exist and zero AST `Name`/`Attribute`/`Import`/`ImportFrom`/`ClassDef` nodes in `track_gen/` reference `TrackGenConfig`, `GateGenConfig`, `CourseConfig`, or `GeneratorSpec`.
- In `tests/test_public_api.py` and `tests/test_public_api_full.py`: update curated `__all__` expectations (drop `TrackGenConfig`, `GateGenConfig`, `CourseConfig`, `GeneratorSpec`, `legacy`; include lazy `"presets"`), and add tests pinning Review Focus #1 (`import track_gen` loads zero `plugin`/`pipeline`/`torch`/`scipy`/generator modules; `tg.presets is presets`; unknown attribute raises `AttributeError`).

- [ ] **Step 3: Run architecture gate and public API tests**

Run: `WARP_CACHE_PATH="$PWD/.superpowers/warp-cache" .venv/bin/pytest tests/test_architecture_dag.py tests/test_public_api.py tests/test_public_api_full.py tests/test_ops.py -q`
Expected: 100% PASS, 0 failures.

- [ ] **Step 4: Commit Task 3**

```bash
git add -A
git commit -m "refactor(testing): migrate conformance kit to PipelineSpec/Stage and enforce legacy deletion in DAG gate"
```

---

### Task 4: Migrate Core Pipeline, Plugin, Stage, Facade, Course, Conformance, and Repulsive Test Suites

**Files:**
- Delete: `tests/test_course_config.py` (or any tests exclusively testing deleted `CourseConfig` / `GeneratorSpec` / `TrackGenConfig` flat-conflict / `legacy.to_pipeline_spec` surfaces)
- Modify: `tests/_plugin_toys.py`, `tests/_stage_toys.py`, `tests/_broken_toys.py`, `tests/test_plugin_*.py`, `tests/test_stage_plugins.py`, `tests/test_gate_stage_plugins.py`, `tests/test_pipeline_*.py`, `tests/test_gate_presets.py`, `tests/test_gate_generator*.py`, `tests/test_track_generator_facade.py`, `tests/test_generator_registry.py`, `tests/test_generator_params.py`, `tests/test_conformance.py`, `tests/test_components*.py`, `tests/test_course*.py`, `tests/test_caller_capture_*.py`, `tests/test_inplace_regen_*.py`, `tests/test_host_segments.py`, `tests/test_bounded_*.py`, `tests/test_commit.py`, `tests/test_gate_commit.py`, `tests/test_external.py`, `tests/test_fail_bits.py`, `tests/test_no_host_sync.py`, `tests/test_private_pipeline_allocation.py`, `tests/test_program_capture_cuda.py`, `tests/test_stream_capture_cuda.py`, `tests/test_repulsive_*.py`, `tests/test_generate_repulsive.py`

**Interfaces:**
- Consumes: Task 1–3 public & testing APIs (`presets.track`, `presets.gates`, `TrackGenerator.spec`, `GateGenerator.spec`, `Course.track`, `Course.gates`, `Stage`, `preset_kwargs=`).
- Produces: Clean, green core test suite covering every behavioral contract plus Review Focus #2 (wrong-type / wrong-family construction errors), #3 (`Repulsive.capacity()` governing `raw` without redundant `num_points=`), and #4 (`assert_caller_capturable` on `.spec`).

- [ ] **Step 1: Update shared test toys (`tests/_plugin_toys.py`, `_stage_toys.py`, `_broken_toys.py`) to `Stage`-only**

Convert any remaining `GeneratorSpec` toy generators used by active tests to minimal `Stage` subclasses; remove tests/toys solely testing the retired `GeneratorSpec` ABI or `from_legacy`.

- [ ] **Step 2: Migrate plugin, stage, pipeline, facade, conformance, and course tests**

Migrate all calls from `TrackGenConfig(...)` / `GateGenConfig(...)` / `CourseConfig(...)` / `legacy.to_*` / `gen.config` / `config=` to `presets.track(...)` / `presets.gates(...)` / `Course.track(...)` / `Course.gates(...)` / `gen.spec` / `preset_kwargs=`. Add explicit assertions for Review Focus #2 (rejecting non-`PipelineSpec`, wrong track/gate family, and non-`Stage` registry adds) and Review Focus #3 (`presets.track(num_envs=2, device="cpu", generator="repulsive", generator_params={"repulsive_stages": (16, 32, 64)})` builds with raw capacity `64` without passing `num_points=64`).

- [ ] **Step 3: Run all migrated core CPU tests**

Run:
```bash
WARP_CACHE_PATH="$PWD/.superpowers/warp-cache" .venv/bin/pytest \
  tests/test_plugin_*.py tests/test_stage_plugins.py tests/test_gate_stage_plugins.py \
  tests/test_pipeline_*.py tests/test_gate_presets.py tests/test_gate_generator*.py \
  tests/test_track_generator_facade.py tests/test_generator_registry.py tests/test_generator_params.py \
  tests/test_conformance.py tests/test_components.py tests/test_course_track.py \
  tests/test_course_gates.py tests/test_course_gates_3d.py tests/test_course_composition.py \
  tests/test_course_line.py tests/test_caller_capture_cpu.py tests/test_inplace_regen_cpu.py \
  tests/test_host_segments.py tests/test_bounded_loop.py tests/test_commit.py \
  tests/test_gate_commit.py tests/test_external.py tests/test_fail_bits.py \
  tests/test_no_host_sync.py tests/test_private_pipeline_allocation.py \
  tests/test_repulsive_*.py tests/test_generate_repulsive.py \
  -m "not cuda and not slow" -q
```
Expected: 100% PASS, 0 failures.

- [ ] **Step 4: Commit Task 4**

```bash
git add -A
git commit -m "test: migrate core plugin, pipeline, facade, course, conformance, and repulsive suites to PipelineSpec"
```

---

### Task 5: Migrate Remaining Test Suites, `benchmarks/`, and `viz/`

**Files:**
- Modify: all remaining test files referencing `TrackGenConfig`, `GateGenConfig`, `CourseConfig`, `GeneratorSpec`, `legacy`, or `.config` (including `tests/test_types.py`, `tests/test_config_contracts.py`, `tests/test_collision*.py`, `tests/test_localize*.py`, `tests/test_checkpoints*.py`, `tests/test_progress*.py`, `tests/test_props*.py`, `tests/test_heightfield*.py`, `tests/test_warp_*.py`, `tests/test_generate_*.py`, `tests/test_zprofile*.py`, `tests/test_zknots.py`, `tests/test_track_3d.py`, `tests/test_gate_3d.py`, `tests/test_difficulty_axes*.py`, `tests/test_dynamic_knobs*.py`, `tests/test_render_*.py`, `tests/tools/*.py`)
- Modify: all 7 `benchmarks/*.py` and 14 `viz/*.py` scripts

**Interfaces:**
- Consumes: Task 1–4 APIs + `tests/_oracle/config.py::OracleConfig` and `tests/_reference_generators/_legacy_inflate.py` (for PR9/oracle kernel tests).
- Produces: Zero remaining references to deleted legacy surfaces across `tests/`, `benchmarks/`, and `viz/`.

- [ ] **Step 1: Migrate all remaining test files (CPU + CUDA test modules) and `tests/tools/*.py`**

Update `tests/test_types.py` and `tests/test_config_contracts.py` to test `Layout`, `BatchSpec`, `PipelineSpec`, `StageRef`, and typed `Params` validation (removing deleted `TrackGenConfig`/`GateGenConfig` tests). Migrate all generator, utility, dynamic-knob, difficulty-axis, 3D, and warp kernel tests to `presets.track(...)` / `presets.gates(...)` / `alloc_gate_sequence(Layout(...))` / `finalize_gate_sequence(gates, ...)` (and `OracleConfig` solely for PyTorch oracle / PR9 reference tests).

- [ ] **Step 2: Migrate all `benchmarks/*.py` and `viz/*.py` scripts**

Update every `benchmarks/` and `viz/` script off `TrackGenConfig`/`GateGenConfig`/`CourseConfig`/`gen.config` onto `presets.track(...)`, `presets.gates(...)`, `Course.track(...)`, `Course.gates(...)`, and `gen.spec`.

- [ ] **Step 3: Verify zero stale legacy references in `tests/`, `benchmarks/`, and `viz/` and run CPU tests**

Run:
```bash
rg --no-ignore "TrackGenConfig|GateGenConfig|CourseConfig|GeneratorSpec|pipeline\.legacy|from_legacy" track_gen tests benchmarks viz || true
```
Expected: zero code matches (only `tests/test_architecture_dag.py`'s ban strings if any).

Then run the full non-CUDA, non-slow CPU suite (excluding `test_doc_snippets.py` / `test_generator_docs.py` until Task 6, and noting macOS ARM64 pre-existing `_oracle` float32 test if hit):
```bash
WARP_CACHE_PATH="$PWD/.superpowers/warp-cache" .venv/bin/pytest \
  --ignore=tests/test_doc_snippets.py --ignore=tests/test_generator_docs.py \
  -m "not cuda and not slow" -q
```
Expected: 0 new failures.

- [ ] **Step 4: Commit Task 5**

```bash
git add -A
git commit -m "test,bench,viz: migrate remaining test suites, benchmarks, and viz scripts to pure PipelineSpec"
```

---

### Task 6: Rewrite `README.md`, Public Docstrings, Sphinx Ext/Allowlist, and Active `.rst` Docs & Tutorials

**Files:**
- Modify: `README.md`
- Modify: `docs/_ext/trackgen_public_modules.py`, `docs/_tools/nitpick_allowlist.txt`
- Modify: `docs/contributing/writing-a-generator.rst`, `docs/contributing/writing-a-gate-generator.rst`, `docs/contributing/writing-a-stage.rst`, `docs/contributing/writing-a-component.rst`, `docs/contributing/testing-a-plugin.rst`, `docs/contributing/plugin-abis.rst`, `docs/contributing/packaging-a-plugin.rst`, `docs/contributing/overview.rst`
- Modify: `docs/configuration/reference.rst`, `docs/configuration/tuning.rst`
- Modify: `docs/reference/*.rst`, `docs/tutorials/*.rst`, `docs/user-guide/*.rst`, `docs/utilities/*.rst`, `docs/how-it-works/*.rst`, `docs/getting-started/concepts.rst`, `docs/relaxation/overview.rst`, `docs/tracks-25d.rst`, `docs/gates-3d.rst`
- Modify: `tests/test_doc_snippets.py`, `tests/test_generator_docs.py` (only if assertions reference deleted symbol names)

**Interfaces:**
- Consumes: Final Task 1–5 public API surface (`presets.track`, `presets.gates`, `PipelineSpec`, `TrackGenerator.spec`, `GateGenerator.spec`, `Course.track`, `Course.gates`, `Stage`, `check_generator(..., preset_kwargs=...)`).
- Produces: 100% runnable documentation & tutorials passing `tests/test_doc_snippets.py` and `tests/test_generator_docs.py` (Review Focus #5).

- [ ] **Step 1: Update `docs/_ext/trackgen_public_modules.py`, `docs/_tools/nitpick_allowlist.txt`, and `README.md`**

Remove `track_gen.pipeline.legacy` from `PUBLIC_MODULES` in `trackgen_public_modules.py`. Clean any deleted classes from `nitpick_allowlist.txt`. Rewrite `README.md` examples to `tg.TrackGenerator(tg.presets.track(...))`, `tg.GateGenerator(tg.presets.gates(...))`, and `Course.track(...)` / `Course.gates(...)`.

- [ ] **Step 2: Rewrite plugin tutorials & reference docs (`docs/contributing/*.rst`, `docs/configuration/*.rst`, `docs/reference/*.rst`)**

Migrate `docs/contributing/writing-a-generator.rst` (`acme.wobbly` and `acme.star`) from `GeneratorSpec` to `Stage` subclasses with typed `Params`. Update `docs/configuration/reference.rst`, `docs/reference/api.rst`, `docs/reference/plugin.rst`, `docs/reference/pipeline.rst`, and `docs/reference/*-contracts.rst` to document `PipelineSpec`, `presets`, `Stage`, `.spec`, and `Course.track`/`Course.gates`.

- [ ] **Step 3: Rewrite user-guide, tutorial, utility, and how-it-works `.rst` pages + public docstrings**

Update all remaining active `.rst` pages (`docs/tutorials/`, `docs/user-guide/`, `docs/utilities/`, `docs/how-it-works/`, `docs/getting-started/`, `docs/relaxation/`, `docs/tracks-25d.rst`, `docs/gates-3d.rst`) and any remaining public docstrings in `track_gen/` that still contain `TrackGenConfig`, `GateGenConfig`, `CourseConfig`, `GeneratorSpec`, `pipeline.legacy`, or `.config` snippets.

- [ ] **Step 4: Run `tests/test_doc_snippets.py` and `tests/test_generator_docs.py`**

Run: `WARP_CACHE_PATH="$PWD/.superpowers/warp-cache" .venv/bin/pytest tests/test_doc_snippets.py tests/test_generator_docs.py -m "not cuda" -q`
Expected: 100% PASS, 0 failures.

- [ ] **Step 5: Commit Task 6**

```bash
git add -A
git commit -m "docs: rewrite README, tutorials, reference pages, and docstrings for pure PipelineSpec and Stage API"
```

---

### Task 7: Byte-Exact Parity Verification, Full CPU Suite, and DGX Spark CUDA Validation

**Files:**
- Verify only (fix any surfaced regressions with TDD before committing).

**Interfaces:**
- Consumes: Complete branch after Tasks 1–6.
- Produces: Verified byte-exact numerical parity against `f77e807` + 100% green CPU and NVIDIA GB10 CUDA test suites.

- [ ] **Step 1: Verify byte-exact numerical parity against pre-refactor baseline `f77e807`**

Compare default `presets.track(...)` (all 6 built-in generators: `bezier`, `hull`, `polar`, `voronoi`, `checkpoint`, `repulsive`) and `presets.gates(...)` (all 5 built-in gate generators) output hashes on CPU between `f77e807` and `HEAD`.
Expected: 100% bit-for-bit identical SHA-256 digests on every array field.

- [ ] **Step 2: Run full local CPU verification suite**

Run:
```bash
WARP_CACHE_PATH="$PWD/.superpowers/warp-cache" .venv/bin/pytest \
  tests/test_architecture_dag.py tests/test_public_api.py tests/test_public_api_full.py \
  tests/test_doc_snippets.py tests/test_generator_docs.py tests/test_conformance.py \
  tests/test_repulsive_clearance_pipeline.py tests/test_pipeline_parity.py \
  tests/test_no_host_sync.py -q
```
Expected: 100% PASS, 0 failures.

- [ ] **Step 3: Rsync to DGX Spark (`spark-home`) and run full CUDA test suite on NVIDIA GB10**

Run:
```bash
rsync -az --delete --exclude '.git' --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' --exclude '.superpowers' --exclude '*.egg-info' \
  /Users/antoiner/code/TrackGen/.worktrees/0.4-layered-dag/ spark-home:~/claude-scratch/trackgen-0.4-layered-dag/
ssh spark-home 'cd "$HOME/claude-scratch/trackgen-0.4-layered-dag" && .venv/bin/pytest -m cuda -q'
```
Expected: 100% PASS, 0 failures across the entire CUDA suite (including CUDA doc snippets, capture, conformance, and course composition).

- [ ] **Step 4: Final whole-branch review and fix pass**

Dispatch a fresh whole-branch `code-reviewer` subagent reviewing `f77e807..HEAD` against `docs/superpowers/specs/2026-12-13-pure-pipeline-spec-design.md`, fix any Critical/Important findings, re-verify affected CPU + Spark CUDA tests, and report results.
