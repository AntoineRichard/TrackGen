# TrackGen 0.4 Modularity Refactor — Strict Layered DAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate `track_gen/_src/`, break all 9 subpackage cycles and 3 module SCCs, generalize the 6-file Repulsive backdoor, decompose `track_gen/pipeline/planner.py`, enforce the strict 6-layer DAG in CI via AST testing, and validate byte-exact CPU & DGX Spark CUDA parity.

**Architecture:** Reorganize `track_gen/` into a strict acyclic layered DAG (`L0 _types` → `L1a exec/interop` → `L1b results` → `L2a ops` → `L2b seeds/plugin` → `L2c _kernels` → `L2d public utilities` → `L3 stages` → `L4a pipeline` → `L4b tools` → `L5 _facades/course/__init__`, plus orthogonal `testing`), replacing hardcoded Repulsive plumbing with private built-in stage hooks and splitting `planner.py` into `_validate.py`, `_allocate.py`, `_compile.py`, and `planner.py`.

**Tech Stack:** Python ≥3.10 (`uv`, `.venv`), NVIDIA Warp (`warp-lang>=1.18,<2`), NumPy, PyTorch (optional dev/interop), pytest, local CPU + remote DGX Spark (`spark-home` / `NVIDIA GB10`) CUDA.

**Spec:** `docs/superpowers/specs/2026-12-13-modularity-layered-dag-design.md`

## Global Constraints

- Work exclusively inside `.worktrees/0.4-layered-dag` on branch `refactor/0.4-layered-dag` (branched off `v3` `b920c7f3`; never touch `main` or `v3`).
- Preserve 100% public `track_gen.*` API compatibility, `track_gen.__all__`, `API_VERSION`, `registry.available(...)`, `DOMAINS`, and `PLUGIN_CHANNEL`.
- Preserve lazy import invariants (`tests/test_public_api.py`): `import track_gen` MUST NOT import `track_gen.plugin`, `torch`, `scipy`, or any generator module; `import track_gen.plugin` MUST NOT load built-ins or query entry points until first lookup.
- Preserve byte-exact CPU and CUDA numerical outputs, CUDA-graph capture safety (`GraphRunner`), and launch counts (including zero extra `_derive_valid_k` launch on Repulsive tracks).
- Leave ZERO zombie shims (`track_gen/_src/` must not exist when complete).
- Verify local CPU tests after every task and validate CUDA kernels, CUDA graph capture/replay, Repulsive CUDA tests, and golden parity on DGX Spark (`spark-home`) before completion.

## Review Focus

1. **Lazy import regression via top-level imports:** Moving `# noqa: PLC0415` imports to module top level in `results.py`, `plugin/`, `stages/`, or `pipeline/` could accidentally make `import track_gen` pull in `track_gen.plugin`, `torch`, `scipy`, or built-in generators — pinned by `tests/test_public_api.py` in Tasks 1, 2, 5, and 6.
2. **Repulsive gate pipelines vs. track pipelines:** `presets.gates(generator="repulsive", source="stations" | "relaxed_stations")` must NOT require or append track-only `post_validity.repulsive_barriers` — pinned by explicit gate-pipeline Repulsive test in Task 3.
3. **Repulsive out-of-place validity launch count & fail-bit preservation:** `RepulsiveBarriersValidity` must preserve bits 0–7 from `ValidityDefault` AND OR bits 8–9 (`repulsive_disc`, `repulsive_wall`) into `valid.fail` while keeping `track.valid` directly exported (no extra `_derive_valid_k` launch) — pinned by launch-trace and bitmask tests in Task 3.
4. **AST relative-import edge resolution:** `from .. import foo` inside a subpackage must resolve to `track_gen.foo`, and `if TYPE_CHECKING:` branches must be excluded while function-local runtime imports ARE included — pinned by self-tests in `tests/test_architecture_dag.py` in Task 6.
5. **CUDA graph capture & cross-stream allocation safety on real GPU:** Moving `_fill`, `_refuse_capture`, `_finished_band_validity_oop_k`, and `pipeline/` stages must stay 100% allocation-free and sync-free during CUDA graph capture on NVIDIA GB10 — pinned by Spark CUDA pytest validation in Task 6.

---

### Task 1: Extract L0 `_types/`, L1a `exec/_fill.py`, and L1b `results.py`

**Files:**
- Create: `track_gen/_types/__init__.py`
- Create: `track_gen/_types/runtime.py`
- Create: `track_gen/_types/layout.py`
- Create: `track_gen/_types/configs.py`
- Create: `track_gen/exec/_fill.py`
- Modify: `track_gen/exec/context.py`
- Modify: `track_gen/ops/fill.py`
- Modify: `track_gen/ops/check.py`
- Modify: `track_gen/results.py`
- Modify: `track_gen/seeds.py`
- Modify: `track_gen/exec/__init__.py`, `exec/_compat.py`, `exec/host.py`, `exec/runner.py`, `interop/torch.py`
- Temporary bridge (removed in Task 5): `track_gen/_src/runtime.py`, `track_gen/_src/types.py` thin re-exports while `_src/` callers migrate incrementally across Tasks 2–5.

**Interfaces:**
- Produces:
  - `track_gen/_types/runtime.py`: `check_array`, `_check_arr`, `_outside_track_gen_stacklevel()`, `_is_attr_key(key: str) -> bool`, plus all existing helpers from `_src/runtime.py` (`_canonical_device`, `_warp_device`, etc.) with ZERO `track_gen.*` imports.
  - `track_gen/_types/layout.py`: `Layout`, `_layout_key`, `_fmt_layout`, and pure layout helpers (ZERO `track_gen.*` imports except `.runtime`).
  - `track_gen/_types/configs.py`: `TrackGenConfig`, `GateGenConfig` (ZERO `track_gen.*` imports except `.runtime`/`.layout`).
  - `track_gen/exec/_fill.py`: `fill(ctx, arr, value)` and its fill Warp kernels (imports only `_types` and `exec`).
  - `track_gen/results.py`: `Layout` (re-exported from `_types`), `Track`, `GateSequence`, `Centerline`, `_MEMBER_SCHEMA`, `_validate_against`, `_refuse_capture`, `_copy_from`, `_clone`, `_alloc`, and all existing public exports of `track_gen.results` (imports `_types` and `exec` at top level, ZERO deferred `exec` or `stages.channels` imports).

- [ ] **Step 1: Move fill kernels into `track_gen/exec/_fill.py` and break `exec ↔ ops`**

Move the core fill kernels and `fill()` from `track_gen/ops/fill.py` into `track_gen/exec/_fill.py`. Update `track_gen/exec/context.py` to import `fill` from `._fill` at top level (removing the deferred `from ..ops.fill import fill` at line ~416). Re-export `fill` and kernels from `track_gen/ops/fill.py` so `track_gen.ops.fill` callers stay unchanged.

- [ ] **Step 2: Create L0 `track_gen/_types/` (`runtime.py`, `layout.py`, `configs.py`, `__init__.py`)**

Move `check_array` (from `ops/check.py`, which re-exports it), `_outside_track_gen_stacklevel` (from `_src/generator_binding.py`), an L0 attribute-key validator (`_is_attr_key` matching `^[A-Za-z_]\w*(\.[A-Za-z_]\w*)+$`), and all helpers from `_src/runtime.py` into `track_gen/_types/runtime.py`. Split `Layout` into `track_gen/_types/layout.py` and `TrackGenConfig`/`GateGenConfig` into `track_gen/_types/configs.py`. Verify zero `track_gen.*` imports outside `_types` inside `track_gen/_types/`.

- [ ] **Step 3: Move `Track`, `GateSequence`, `Centerline`, and `_refuse_capture` into L1b `track_gen/results.py`**

Move result dataclasses, schemas, `copy_from`, `clone`, `alloc`, and `_refuse_capture` from `_src/types.py` into `track_gen/results.py`, importing `_types` and `exec` at top level (no deferred `exec` or `stages.channels` imports). Update `exec/`, `interop/`, `seeds.py`, and `ops/` imports off `_src.runtime` / `_src.types` onto `_types` / `results`. Keep temporary thin re-exports in `_src/runtime.py` and `_src/types.py` until Task 5 deletes `_src/`.

- [ ] **Step 4: Run targeted CPU tests + public API lazy-import check**

Run: `.venv/bin/pytest tests/test_public_api.py tests/test_result_contract.py tests/test_exec_context.py tests/test_seeds.py -q`
Expected: PASS (0 failures).

- [ ] **Step 5: Commit Batch 1**

```bash
git add track_gen/
git commit -m "refactor(types,exec,results): extract L0 _types, L1a exec._fill, L1b results"
```

---

### Task 2: Decouple `plugin/` and `stages/` + Extract `ops/constants.py` & `ops/latch.py`

**Files:**
- Create: `track_gen/plugin/channels.py`
- Create: `track_gen/ops/latch.py`
- Create: `track_gen/stages/_common.py`
- Create: `track_gen/stages/builtins.py`
- Modify: `track_gen/ops/constants.py`
- Modify: `track_gen/plugin/stage.py`, `track_gen/plugin/_registry.py`, `track_gen/plugin/__init__.py`
- Modify: `track_gen/stages/channels.py`, `track_gen/stages/track.py`, `track_gen/stages/gates.py`, `track_gen/stages/params.py`, `track_gen/stages/__init__.py`
- Modify: `track_gen/_src/builtin_params.py`, `track_gen/_src/warp_generate_repulsive.py`, `track_gen/_src/generator_binding.py`, `track_gen/pipeline/program.py`

**Interfaces:**
- Produces:
  - `track_gen/ops/constants.py`: adds `_DOMAIN_SCALE_REF = 4.9029`.
  - `track_gen/ops/latch.py`: `_LATCH_ALL` and `_LATCH_MASKED` kernels (moved from `generator_binding.py`).
  - `track_gen/plugin/channels.py`: `Channel`, `CHANNELS`, `SEED`, `FAIL`, `PERS`, `PER_CLASS`, `DOMAINS`, `PLUGIN_CHANNEL`, `REQUIRED_PORT`, `INTERPS`, `CARRIED_CATALOGUE`, `BUILTIN_FAIL_BITS`, `GATE_FAIL_BITS`, `PLUGIN_FAIL_BITS`, `ELEVATION_GATE_CHANNELS`, `channel_domain`, `family_key`, `is_plugin_channel`, `required_port_domain`, `is_gate_channel` (`stages/channels.py` becomes a clean re-export of `plugin/channels.py`).
  - `track_gen/plugin/_registry.py`: `_preferred(spec)`, `_orderings_of(spec, reg)`, `_default_order(spec, reg)`; lazy `_BUILTIN_LOADER = "track_gen.stages.builtins:register"` loaded via `importlib.import_module` inside `_load_builtins()`.
  - `track_gen/plugin/stage.py`: houses `InputInfo` and `AttributeInfo` dataclasses (re-exported by `pipeline/program.py` and `pipeline/__init__.py`).
  - `track_gen/stages/_common.py`: `_Builtin`, `_tables`, `_carry_ops` (breaking `stages.gates → stages.track`).
  - `track_gen/stages/builtins.py`: `register(reg)` replacing `_src/builtin_plugins.py`.

- [ ] **Step 1: Extract `_DOMAIN_SCALE_REF` to `ops/constants.py` and latch kernels to `ops/latch.py`**

Move `_DOMAIN_SCALE_REF = 4.9029` from `warp_generate_repulsive.py` to `ops/constants.py` (imported by `builtin_params.py` and `warp_generate_repulsive.py`). Move `_LATCH_ALL` and `_LATCH_MASKED` from `generator_binding.py` to `ops/latch.py` (imported by `pipeline/program.py` and `generator_binding.py`). Update `builtin_params.py` and `stages/params.py` to import `_outside_track_gen_stacklevel` from `_types.runtime`.

- [ ] **Step 2: Move channel catalogue & gate ordering metadata into `plugin/`, switch registry bootstrap to lazy `importlib`**

Move channel definitions and helpers from `stages/channels.py` into `plugin/channels.py` and make `stages/channels.py` re-export them (keeping `track_gen.stages.channels.__all__` identical). Update `plugin/stage.py` to import channel helpers from `.channels` at top level (eliminating all 7 deferred `stages.channels` imports). Move `_preferred`, `_orderings_of`, `_default_order` from `stages/gates.py` into `plugin/_registry.py` (re-exporting in `stages/gates.py` if referenced). Move `InputInfo` and `AttributeInfo` into `plugin/stage.py` (re-exported from `pipeline/program.py`). Move `_src/builtin_plugins.py` to `track_gen/stages/builtins.py` and replace `plugin/_registry.py`'s direct `_src.builtin_plugins` import with `importlib.import_module("track_gen.stages.builtins").register(self)` inside `_load_builtins()`.

- [ ] **Step 3: Extract `track_gen/stages/_common.py` to break `stages.gates → stages.track`**

Move `_Builtin`, `_tables`, and `_carry_ops` from `stages/track.py` into `stages/_common.py`, and update `stages/track.py` and `stages/gates.py` to import them from `._common`.

- [ ] **Step 4: Run plugin, stage, and public API tests**

Run: `.venv/bin/pytest tests/test_public_api.py tests/test_plugin_stage.py tests/test_plugin_registry.py tests/test_stages_track.py tests/test_stages_gates.py -q`
Expected: PASS (0 failures).

- [ ] **Step 5: Commit Batch 2**

```bash
git add track_gen/
git commit -m "refactor(plugin,stages,ops): decouple plugin from stages and extract shared leaves"
```

---

### Task 3: Generalize the 6-File Repulsive Backdoor with Private Built-in Stage Hooks

**Files:**
- Create: `track_gen/stages/repulsive.py`
- Modify: `track_gen/_src/repulsive_clearance.py`
- Modify: `track_gen/_src/warp_generate_repulsive.py`
- Modify: `track_gen/_src/generator_binding.py`
- Modify: `track_gen/plugin/stage.py`
- Modify: `track_gen/plugin/channels.py`
- Modify: `track_gen/stages/__init__.py`, `track_gen/stages/track.py`
- Modify: `track_gen/pipeline/planner.py`, `track_gen/pipeline/presets.py`, `track_gen/pipeline/legacy.py`
- Modify: `tests/test_repulsive_clearance_pipeline.py`

**Interfaces:**
- Produces:
  - `track_gen/plugin/stage.py`:
    - `_PostValidityContract` frozen dataclass (`required_channel: str`, `single_writer_channel: bool`, `locked_read_ports: Mapping[str, str]`, `frozen_channels_after: frozenset[str]`, `required_lift_sources: Mapping[str, tuple[str, str]]`).
    - `Stage._private_channels: ClassVar[Mapping[str, tuple[object, str]]] = MappingProxyType({})`
    - `Stage._required_post_validity: ClassVar[tuple[tuple[str, str], ...]] = ()`
    - `Stage._post_validity_contract: ClassVar[_PostValidityContract | None] = None`
    - `StageBuilder._plan_hint(name: str, default: Any = None) -> Any` (backed by read-only `plan_hints` mapping passed by planner).
  - `track_gen/_src/repulsive_clearance.py`: `_finished_band_validity_oop_k` and `finished_band_validity_out_of_place(ctx, outer, inner, count, barriers, stride, valid_in, fail_in, valid_out, fail_out) -> None`.
  - `track_gen/stages/repulsive.py`: `RepulsiveBarriersValidity(_Builtin)` with `kind = "post_validity"`, `name = "repulsive_barriers"`, registered in private built-in catalogue (`stages/__init__.py`), declaring `_post_validity_contract`, reading `outer`/`inner`/`count`/`barriers`/`valid`/`fail`, writing `valid`/`fail` out-of-place, and reserving `{"repulsive_disc": 8, "repulsive_wall": 9}`.

- [ ] **Step 1: Add out-of-place `_finished_band_validity_oop_k` in `repulsive_clearance.py`**

Add `_finished_band_validity_oop_k` and `finished_band_validity_out_of_place(...)` writing `fail_out[e] = fail_in[e] | own` and `valid_out[e] = 0 if own != 0 else valid_in[e]` (keeping existing `finished_band_validity_inplace` only if directly called by unit tests).

- [ ] **Step 2: Add private built-in hooks on `Stage` / `StageBuilder` and remove `RepulsiveBarriers` from `plugin/`**

Add `_PostValidityContract`, `Stage._private_channels`, `Stage._required_post_validity`, `Stage._post_validity_contract`, and `StageBuilder._plan_hint(name, default=None)` in `plugin/stage.py`. Remove `from .._src.repulsive_clearance import RepulsiveBarriers` and `"gen.repulsive.barriers"` from `plugin/stage.py` and `plugin/channels.py`; have channel lookup / `_check_stage` / `_Plan` resolve any channel declared in a built-in stage's `_private_channels`.

- [ ] **Step 3: Implement `track_gen/stages/repulsive.py`, update `Repulsive`, strip `ValidityDefault`, and generalize planner/presets/legacy**

Create `RepulsiveBarriersValidity` in `track_gen/stages/repulsive.py` (`kind="post_validity"`, `name="repulsive_barriers"`, registered in private `stages/__init__.py` catalogue alongside `CATALOGUE_STAGES`, updating `_check_builtin_stage` to allow `_private_channels`). On `Repulsive` (`warp_generate_repulsive.py`), declare `_private_channels = MappingProxyType({"gen.repulsive.barriers": (RepulsiveBarriers, "env")})`, `_required_post_validity = (("post_validity", "repulsive_barriers"),)`, and read `b._plan_hint("constant_half_width", 0.0)` instead of `getattr(b, "_repulsive_half_width", 0.0)`. Remove `repulsive_barriers` parameter and barrier logic from `ValidityDefault` (`stages/track.py`) and remove `repulsive_half_width` / `_repulsive_half_width` monkey-patching from `_GeneratorSlot` (`stages/track.py`) and `generator_binding.py`. Replace `_check_repulsive_clearance` in `planner.py` with generic `_check_post_validity_contracts(slots, writers, gate)` enforcing all 5 invariants of `_PostValidityContract` (skipped when `gate=True`) and passing `plan_hints={"constant_half_width": float(...)}` when a constant width stage precedes validity. Update `presets.track` and `legacy.to_pipeline_spec` to append `_required_post_validity` refs after the last `validity` stage (deduplicated; untouched in `presets.gates`).

- [ ] **Step 4: Update internal assertions & add Review Focus tests in `tests/test_repulsive_clearance_pipeline.py`**

Update the 4 internal assertions in `tests/test_repulsive_clearance_pipeline.py` (3 `PlanError` regexes matching generic `{_label(gen_slot.ref)}` error wording + `builder._plan_hint("constant_half_width") == 0.1`), and add tests verifying:
  - `presets.gates(generator="repulsive", ...)` builds and runs without track-only `post_validity`,
  - `RepulsiveBarriersValidity` preserves bits 0–7 from `ValidityDefault` while ORing bits 8–9 and exports `track.valid` directly with zero extra `_derive_valid_k` launch,
  - omitting `post_validity`, rewiring ports, spoofing `"gen.repulsive.barriers"`, mutating geometry after `post_validity`, or rewiring `lift` all raise `PlanError`.

- [ ] **Step 5: Run all Repulsive + conformance + planner tests**

Run: `.venv/bin/pytest tests/test_repulsive_clearance_pipeline.py tests/test_repulsive*.py tests/test_conformance.py -k "not cuda" -q`
Expected: PASS (0 failures).

- [ ] **Step 6: Commit Batch 3**

```bash
git add track_gen/ tests/test_repulsive_clearance_pipeline.py
git commit -m "refactor(stages,pipeline,plugin): replace 6-file Repulsive backdoor with generic post-validity contract"
```

---

### Task 4: Decompose `pipeline/planner.py`, Move `_binding.py` & `_legacy_inflate.py`, Break `tools ↔ course`

**Files:**
- Create: `track_gen/pipeline/_binding.py` (moved from `track_gen/_src/generator_binding.py` + `_GeneratorSlot` from `stages/track.py`)
- Create: `track_gen/pipeline/_legacy_inflate.py` (extracted PR9 `_Scratch`, `_registered_generator_spec`, `_reject_stage_class`, `_inflate_warp_alloc`, `_inflate_warp`, `_run_pipeline` from `_src/warp_pipeline.py`)
- Create: `track_gen/pipeline/_validate.py`
- Create: `track_gen/pipeline/_allocate.py`
- Create: `track_gen/pipeline/_compile.py`
- Modify: `track_gen/pipeline/planner.py` (thin public entry point)
- Modify: `track_gen/pipeline/legacy.py` (imports `_binding` and `_validate`, NEVER `planner`)
- Modify: `track_gen/pipeline/program.py`, `track_gen/pipeline/presets.py`, `track_gen/pipeline/__init__.py`
- Modify: `track_gen/stages/track.py` (remove `_GeneratorSlot`)
- Modify: `track_gen/_src/warp_pipeline.py` (pure kernels only)
- Modify: `track_gen/tools/_component.py` & `track_gen/_src/course.py` (replace `isinstance(producer, Course)` with `_unwrap_producer_for_context()` hook, deduplicate `_user_stacklevel` onto `_types.runtime._outside_track_gen_stacklevel`)
- Modify: `tests/` files calling `warp_pipeline._inflate_warp*` / `_run_pipeline` / `_registered_generator_spec`

**Interfaces:**
- Produces:
  - Strict acyclic `pipeline/` internal order: `spec` → `{_binding, _validate}` → `{_legacy_inflate, legacy}` → `_allocate` → `_compile` → `planner` (and `program` / `producer` / `ingest` / `presets` with zero cycles).
  - `track_gen/pipeline/planner.py`: preserves exact public `PlanError`, `build(...)`, and any internal symbols re-exported for tests (`_check_capacity`, etc. imported from `_validate`).
  - `track_gen/tools/_component.py`: zero imports of `course` (uses `getattr(producer, "_unwrap_producer_for_context", None)` hook implemented on `Course`).

- [ ] **Step 1: Move `generator_binding.py` + `_GeneratorSlot` into `track_gen/pipeline/_binding.py`**

Move `_src/generator_binding.py` and `_GeneratorSlot` (from `stages/track.py`) into `track_gen/pipeline/_binding.py`. Clean up all top-level imports (zero cycles with `program.py`, `stages.gates`, or `stages.track`). Update internal callers (`track_generator.py`, `gate_generator.py`, `pipeline/legacy.py`, `pipeline/planner.py`).

- [ ] **Step 2: Extract PR9 reference composition helpers into `track_gen/pipeline/_legacy_inflate.py`**

Move `_Scratch`, `_registered_generator_spec`, `_reject_stage_class`, `_inflate_warp_alloc`, `_inflate_warp`, and `_run_pipeline` from `_src/warp_pipeline.py` into `track_gen/pipeline/_legacy_inflate.py`. Verify `_src/warp_pipeline.py` now has ZERO imports of `pipeline`, `plugin`, or `generator_binding`. Update the 14+ test files and `tests/_reference_generators/warp_pipeline.py` to import `_inflate_warp*` / `_run_pipeline` / `_registered_generator_spec` from `track_gen.pipeline._legacy_inflate`.

- [ ] **Step 3: Split `pipeline/planner.py` into `_validate.py`, `_allocate.py`, `_compile.py`, and thin `planner.py`**

Extract validation (`PlanError`, `_Slot`, `_check_capacity`, shape/topology/channel/agreement/post-validity checks) into `_validate.py`, buffer planning (`_Plan`, `_Family`, `_Carry`, `_StagePlan`, `out=` overlap registry, buffer allocation) into `_allocate.py`, and compilation (`_build`, stage build/commit/segment/Program wiring) into `_compile.py`. Update `pipeline/legacy.py` to import `_check_capacity` from `._validate` (NEVER `planner`), and remove deferred `# noqa: PLC0415` imports across `pipeline/`.

- [ ] **Step 4: Break `tools._component ↔ course` cycle**

Add `_unwrap_producer_for_context(self)` returning `self.generator` on `Course`, and update `track_gen/tools/_component.py` to check `unwrap = getattr(producer, "_unwrap_producer_for_context", None)` instead of importing `Course`. Replace `_user_stacklevel()` in `tools/_component.py` with `_outside_track_gen_stacklevel` from `_types.runtime`.

- [ ] **Step 5: Run pipeline, tools, course, and parity CPU tests**

Run: `.venv/bin/pytest tests/test_pipeline*.py tests/test_course*.py tests/test_tools*.py tests/test_component*.py tests/test_private_pipeline_allocation.py tests/test_commit.py -k "not cuda" -q`
Expected: PASS (0 failures).

- [ ] **Step 6: Commit Batch 4**

```bash
git add track_gen/ tests/
git commit -m "refactor(pipeline,tools): decompose planner, isolate _binding/_legacy_inflate, break tools<->course"
```

---

### Task 5: Eliminate `track_gen/_src/` Completely & Update All Callers

**Files:**
- Create: `track_gen/_kernels/__init__.py` + move pure kernel & built-in generator modules into `track_gen/_kernels/` (`builtin_params.py`, `builtin_stage.py`, `collision_discs.py`, `collision_frames.py`, `collision_geom.py`, `collision_sdf.py`, `course_line.py`, `repulsive_barrier_energy.py`, `repulsive_clearance.py`, `repulsive_parallel_energy.py`, `repulsive_parallel_proposals.py`, `repulsive_tangent_energy.py`, `rng_kernels.py`, `rng_utils.py`, `warp_gate.py`, `warp_generate.py`, `warp_generate_checkpoint.py`, `warp_generate_checkpoint_gates.py`, `warp_generate_gates.py`, `warp_generate_hull.py`, `warp_generate_polar.py`, `warp_generate_polar_gates.py`, `warp_generate_repulsive.py`, `warp_generate_voronoi.py`, `warp_generate_voronoi_gates.py`, `warp_pipeline.py`, `warp_relax.py`, `warp_width.py`, `warp_zprofile.py`)
- Create: `track_gen/_facades/__init__.py`, `track_gen/_facades/track_generator.py`, `track_gen/_facades/gate_generator.py`
- Modify (promote from shims to full modules): `track_gen/checkpoints.py`, `track_gen/collision.py`, `track_gen/heightfield.py`, `track_gen/localize.py`, `track_gen/progress.py`, `track_gen/props.py`, `track_gen/course.py`, `track_gen/__init__.py`
- Delete: entire `track_gen/_src/` directory
- Modify: all remaining references to `track_gen._src` across `track_gen/`, `tests/`, `benchmarks/`, `viz/`, `docs/`

**Interfaces:**
- Produces:
  - Complete absence of `track_gen/_src/`.
  - `track_gen/__init__.py` preserves exact `__all__` and lazy import behavior.
  - All L2c modules live under `track_gen/_kernels/`, all L2d utilities live at `track_gen/{checkpoints,collision,heightfield,localize,progress,props}.py`, and L5 facades live under `track_gen/_facades/` + `track_gen/course.py`.

- [ ] **Step 1: Move pure kernel modules to `track_gen/_kernels/` and update internal imports**

Move the 29 pure kernel / built-in generator modules from `_src/` into `track_gen/_kernels/` with `git mv`, create `track_gen/_kernels/__init__.py` (empty / minimal so importing one kernel does not eagerly load others), and fix relative imports inside `_kernels/`, `stages/`, `pipeline/`, and `tools/`.

- [ ] **Step 2: Promote utilities (`checkpoints`, `collision`, `heightfield`, `localize`, `progress`, `props`) and `course.py`, move facades to `_facades/`, delete `_src/`**

Replace the 7 thin top-level re-export shims (`checkpoints.py`, `collision.py`, `heightfield.py`, `localize.py`, `progress.py`, `props.py`, `course.py`) with their full implementations (preserving their exact `__all__`), move `track_generator.py` and `gate_generator.py` into `track_gen/_facades/`, update `track_gen/__init__.py` (preserving exact `__all__` and lazy-loading invariants), and remove `track_gen/_src/` completely.

- [ ] **Step 3: Update all `track_gen._src` imports across `tests/`, `benchmarks/`, `viz/`, and `docs/`**

Mechanically rewrite all remaining `track_gen._src.*` imports in `tests/`, `benchmarks/`, `viz/`, and `docs/` to their exact new module paths (including `tests/test_public_api.py`'s `sys.modules` lazy-load assertions like `'track_gen._kernels.warp_generate_gates'`). Verify `git grep "track_gen\._src"` returns zero matches in `track_gen/`, `tests/`, `benchmarks/`, `viz/`, and `docs/` (excluding historical changelogs/archived specs).

- [ ] **Step 4: Run full CPU pytest suite**

Run: `.venv/bin/pytest -m "not cuda" -q`
Expected: PASS (0 failures across the entire CPU test suite).

- [ ] **Step 5: Commit Batch 5**

```bash
git add -A
git commit -m "refactor: eliminate track_gen._src and promote layered _kernels, utilities, and _facades"
```

---

### Task 6: Add Machine-Enforced CI Architecture Gate, Clean Up `PLC0415`, and Validate on DGX Spark CUDA

**Files:**
- Create: `tests/test_architecture_dag.py`
- Modify: any `track_gen/` files with leftover unnecessary `# noqa: PLC0415` deferred imports

**Interfaces:**
- Produces:
  - `tests/test_architecture_dag.py`: fast (<0.5s) AST test suite enforcing:
    1. Zero subpackage cycles across `track_gen/` (all runtime imports including function-local imports; `if TYPE_CHECKING:` excluded; `from .. import foo` resolved accurately to `track_gen.foo`).
    2. Zero module-level SCCs of size > 1 across `track_gen/`.
    3. Strict `L0`–`L5` + `testing` layer-matrix compliance for every module in `track_gen/` (and zero incoming edges into `_experimental` from `L0`–`L5`).
    4. `track_gen/_src` does not exist and zero files in `track_gen/` or `tests/` import `track_gen._src`.
    5. Zero references to `repulsive` / `RepulsiveBarriers` in `plugin/`, `pipeline/`, or `stages/track.py`.
    6. Explicit, small allowlist of `# noqa: PLC0415` deferred imports (optional `torch`, Warp private internals in `exec/_compat.py`, lazy `testing` imports, and `Registry._load_builtins`).
    7. Self-tests confirming the AST resolver handles `from .. import submod`, function-local imports, and `TYPE_CHECKING` exclusion accurately.

- [ ] **Step 1: Write `tests/test_architecture_dag.py` and run it to surface any remaining violations or unnecessary `PLC0415` deferrals**

Run: `.venv/bin/pytest tests/test_architecture_dag.py -v`
Expected: Identify any leftover layer edge or non-allowlisted `# noqa: PLC0415` import.

- [ ] **Step 2: Clean up all remaining unnecessary `# noqa: PLC0415` deferred imports and make `test_architecture_dag.py` pass 100%**

Hoist now-acyclic deferred imports to module top level across `track_gen/` (re-checking `tests/test_public_api.py` after hoisting so lazy-import invariants stay 100% intact). Re-run `tests/test_architecture_dag.py` and `tests/test_public_api.py`.

Run: `.venv/bin/pytest tests/test_architecture_dag.py tests/test_public_api.py -v`
Expected: PASS (0 failures, < 1s for DAG gate).

- [ ] **Step 3: Run full local CPU pytest suite**

Run: `.venv/bin/pytest -m "not cuda" -q`
Expected: PASS (100% of CPU tests pass, 0 failures).

- [ ] **Step 4: Sync worktree to DGX Spark (`spark-home`) and validate full CUDA test suite on NVIDIA GB10**

Rsync `.worktrees/0.4-layered-dag` to `spark-home:~/claude-scratch/trackgen-0.4-layered-dag` (excluding `.git`, `.venv`, `__pycache__`), install editable into a fresh Spark `uv` venv (or Spark's CUDA venv), and run the full CUDA + CUDA-graph + Repulsive + conformance + golden parity test suite on `cuda:0`.

Run on Spark:
```bash
pytest -m cuda -q
pytest tests/test_architecture_dag.py tests/test_public_api.py tests/test_repulsive_clearance_pipeline.py tests/test_program_capture_cuda.py tests/test_pipeline_parity.py -q
```
Expected: PASS (0 failures on NVIDIA GB10 CUDA).

- [ ] **Step 5: Commit Batch 6**

```bash
git add tests/test_architecture_dag.py track_gen/
git commit -m "test(arch): add CI AST architecture DAG gate and prune obsolete PLC0415 deferrals"
```

---

## Self-Review Check
- **Spec coverage:** Every requirement in `docs/superpowers/specs/2026-12-13-modularity-layered-dag-design.md` (Goals 1–7, L0–L5 layer matrix, all 9 package cycles + 3 SCCs, Repulsive 6-file generalization with all 5 invariants & out-of-place validity kernel, `planner.py` decomposition, `_src/` deletion, AST CI gate, local CPU + DGX Spark CUDA validation) maps to Tasks 1–6.
- **Type & name consistency:** `_types/{runtime,layout,configs}.py`, `exec/_fill.py`, `results.py`, `ops/{constants,latch}.py`, `plugin/channels.py`, `stages/{_common,builtins,repulsive}.py`, `_PostValidityContract`, `_private_channels`, `_required_post_validity`, `_post_validity_contract`, `StageBuilder._plan_hint`, `pipeline/{_binding,_legacy_inflate,_validate,_allocate,_compile,planner}.py`, `_kernels/`, `_facades/` match identically across every task.
- **Review Focus coverage:** All 5 high-risk failure modes have explicit test assertions in Tasks 1, 2, 3, 5, and 6.
