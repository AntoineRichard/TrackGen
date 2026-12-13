# TrackGen 0.4 Modularity Refactor — Strict Layered DAG & Clean Extension Boundaries

**Date:** 2026-12-13
**Base commit:** `b920c7f3` (`v3` / `0.3.0`)
**Target line:** `0.4.0` (isolated worktree branch off `v3`, leaving `0.3.0` / PR #4 untouched)
**Status:** Ready for user approval (builder check complete; all 5 findings resolved)

---

## 1. Intent and Why

TrackGen 0.3.0 has a strong conceptual architecture (`LaunchContext` / `GraphRunner`, channel-based `Stage` DAG, `Program`, `Component`, `Course`) and strong CUDA-graphability discipline, but its physical module layout suffers from severe architectural entropy accumulated across the 0.2 and 0.3 refactors:

- `track_gen/_src/` holds **20,737 LOC (44.3% of the package)** and mixes Layer-0 leaf dataclasses (`types.py`, `runtime.py`), Layer-2 Warp kernels (`warp_generate*.py`, `collision*.py`), and Layer-5 top-level facades (`course.py`, `track_generator.py`, `gate_generator.py`).
- This layer inversion produces **9 bidirectional subpackage cycles** (`_src ↔ pipeline`, `_src ↔ tools`, `_src ↔ seeds`, `_src ↔ exec`, `_src ↔ plugin`, `_src ↔ stages`, `_src ↔ results`, `exec ↔ ops`, `plugin ↔ stages`), **3 module-level circular strongly connected components (SCCs)** (sizes 9, 4, and 2), and **227 `# noqa: PLC0415` deferred imports across 29 files**.
- The Repulsive finished-road barrier check punches a **generator-specific tunnel across 6 files and 5 subpackages** (`plugin/stage.py`, `stages/channels.py`, `pipeline/planner.py`, `_src/generator_binding.py`, `stages/track.py`, `_src/warp_generate_repulsive.py`), including monkey-patching `StageBuilder._repulsive_half_width` and importing `RepulsiveBarriers` inside the generic plugin framework.
- `track_gen/pipeline/planner.py` is a **2,091 LOC monolith** with 68 deferred imports and a circular dependency with `pipeline/legacy.py`.
- There is **no automated architecture gate** in CI to prevent cycles or layer violations from creeping back in.

The goal of this 0.4 refactor is to converge `track_gen` into a **strict, machine-enforced acyclic layered DAG** with clean module boundaries and zero public API or numerical regressions, creating a solid structural foundation before subsequent 0.4 passes (Repulsive graph shrinkage, dead PR9/RNG cleanup, and optional config consolidation).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Zero subpackage cycles and zero module-level SCCs** across all of `track_gen/` (excluding `TYPE_CHECKING`-only imports).
2. **Eliminate `track_gen/_src/` completely** by splitting its contents into their true architectural strata (`_types/`, `_kernels/`, promoted top-level utilities, `stages/`, `pipeline/`, and `_facades/` / `course.py`).
3. **Eliminate the 6-file Repulsive backdoor** by replacing hardcoded Repulsive plumbing with general `Stage` primitives: generic `@wp.struct` channel support, a companion post-validity stage contract (`validity.repulsive_barriers`), and read-only `StageBuilder.plan_hint(...)`.
4. **Decompose `track_gen/pipeline/planner.py`** (2,091 LOC) into cohesive, acyclic internal modules (`_validate.py`, `_allocate.py`, `_compile.py`, plus the thin public `planner.py` entry point) and break the `pipeline.legacy ↔ pipeline.planner` cycle.
5. **Preserve 100% public API compatibility and byte-exact numerical outputs** on both CPU and CUDA relative to `v3` (`b920c7f3`).
6. **Add a machine-enforced CI architecture test** (`tests/test_architecture_dag.py`) that parses `track_gen/` with `ast` and asserts:
   - 0 subpackage cycles,
   - 0 module-level SCCs,
   - every runtime import obeys the declared layer matrix,
   - `track_gen/_src` does not exist,
   - zero unexpected `# noqa: PLC0415` deferred imports outside an explicit small allowlist (e.g., lazy optional `torch` / Warp internals / lazy registry bootstrap).
7. **Update all internal callers** (`track_gen/`, `tests/`, `benchmarks/`, `viz/`, `docs/`) off `track_gen._src.*` onto the new layered paths (or public APIs where appropriate).

### Non-Goals (Deferred to Subsequent 0.4 Passes)
- **Config / `legacy.py` breaking overhaul** (Approach C): `TrackGenConfig`, `GateGenConfig`, `_FlatParams`, and `pipeline/legacy.py` remain functionally intact in this pass.
- **Repulsive solver algorithm or graph-node reduction:** No solver math or launch-count changes in Repulsive (`warp_generate_repulsive.py`, `repulsive_parallel_*.py`); outputs stay byte-identical. (The sole kernel-signature touch is adding an out-of-place `(valid_in, fail_in) -> (valid_out, fail_out)` variant of `_finished_band_validity_k` in `repulsive_clearance.py` so `RepulsiveBarriersValidity` obeys TrackGen's standard out-of-place channel versioning with zero extra launches and byte-exact outputs.)
- **Deleting dead PR9 `_inflate_warp` or `rng_kernels.py` (1,642 LOC):** Those stay intact so this refactor remains purely structural with zero behavioral risk; deleting them is a separate follow-up pass. (`_inflate_warp` / `_inflate_warp_alloc` / `_run_pipeline` move to L4a `pipeline/_legacy_inflate.py` alongside `_binding.py` so `_kernels/warp_pipeline.py` stays pure L2c.)
- **Unifying `warp_width.py` with `warp_relax.py`/`warp_pipeline.py`:** Deferred to a dedicated pass.
- **Splitting `testing/conformance.py` (2,345 LOC) or `course.py` (1,941 LOC) internals:** Only their imports and boundary seams are updated in this pass (leaving internal decomposition to the builder only if trivial and risk-free, otherwise deferred).
- **Expanding the public third-party `track_gen.plugin` API:** The new Repulsive-generalizing extension hooks are private built-in hooks (prefixed `_`, `post_validity` built-in-only kind) so `API_VERSION`, `registry.available("validity")`, `DOMAINS`, and `PLUGIN_CHANNEL` remain 100% unchanged in this pass.

### Anti-Goals
- **No zombie compatibility shims:** Do NOT leave `track_gen/_src/` behind as a directory of forwarding re-exports.
- **No change to `track_gen.__all__` or eager import behavior:** `import track_gen` MUST still NOT import `track_gen.plugin`, `torch`, `scipy`, or any generator module (`tests/test_public_api.py` invariants stay strictly intact).
- **No behavioral or golden-output drift:** Every existing CPU/CUDA test and golden fingerprint must pass without regenerating goldens.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **A — Surgical Cycle-Breaking (Keep `_src/`)** | Fix only the 3 module SCCs, Repulsive backdoor, and `planner.py` split while leaving `_src/` intact. | Smallest test diff, but leaves `_src/` as a 20k-LOC layer-inversion black hole with 9 subpackage cycles intact. | Rejected |
| **B — Layered DAG + Clean `_src/` Split + Repulsive Decoupling** | Split `_src/` into a strict 6-layer acyclic DAG, eliminate all 9 package cycles and 3 SCCs, generalize the Repulsive contract, decompose `planner.py`, update internal test imports, and enforce via CI AST test. | Larger mechanical diff (file moves + updating 119 test files), but permanently fixes modularity with 100% public API and byte-exact output compatibility. | **Selected** |
| **C — Approach B + Breaking Config Overhaul** | Also remove 86 flat fields on `TrackGenConfig`/`GateGenConfig` and delete `pipeline/legacy.py`. | Breaks downstream Racing callers and conflates API redesign with structural refactoring. | Deferred to follow-up |

---

## 4. Target Layered Architecture (Strict Acyclic DAG)

Every Python module in `track_gen/` belongs to exactly one layer `L0`–`L5` (or the orthogonal `testing` conformance package). Runtime imports may ONLY point to **strictly lower layers** (or to strictly earlier sub-tiers within the same layer, as explicitly listed below — never cyclic).

### Layer Hierarchy & Allowed Import Matrix

| Layer | Subpackages / Modules | Allowed Runtime Imports |
| :---: | :--- | :--- |
| **L0** | `track_gen/_types/` (`configs.py`, `layout.py`, `runtime.py`, `__init__.py`) | Standard library, `numpy`, `warp` ONLY. Zero `track_gen.*` imports. Holds `Layout`, `TrackGenConfig`, `GateGenConfig`, `check_array`, `_outside_track_gen_stacklevel`, and attribute-key validation. |
| **L1a** | `track_gen/exec/` (`_compat.py`, `_fill.py`, `context.py`, `errors.py`, `host.py`, `runner.py`, `__init__.py`)<br/>`track_gen/interop/` (`torch.py`, `__init__.py`) | **L0** (`_types`). `interop` may import `exec`. |
| **L1b** | `track_gen/results.py` | **L0–L1a** (`_types`, `exec`). Houses `Track`, `GateSequence`, `Centerline`, `_MEMBER_SCHEMA`, `_validate_against`, `_refuse_capture`, `_copy_from`, `_clone`, `_alloc` directly (re-exporting `Layout` from `_types`). Eliminates the redundant `results.py` re-export shim and all deferred `exec` imports in `_src/types.py`. |
| **L2a** | `track_gen/ops/` (`check.py`, `constants.py`, `curves.py`, `fill.py`, `funcs.py`, `geometry.py`, `hash.py`, `latch.py`, `reduce.py`, `resample.py`, `rng.py`, `sampling.py`, `__init__.py`) | **L0–L1b** (`_types`, `exec`, `results`). Zero imports of `plugin`, `stages`, `_kernels`, `pipeline`, `tools`, or facades. |
| **L2b** | `track_gen/seeds.py`<br/>`track_gen/plugin/` (`_registry.py`, `_specs.py`, `channels.py`, `params.py`, `stage.py`, `__init__.py`) | **L0–L2a** (`_types`, `exec`, `results`, `ops`). `plugin` has ZERO static imports of `stages`, `_kernels`, `pipeline`, `tools`, or facades. |
| **L2c** | `track_gen/_kernels/` (pure Warp kernels, built-in generators, `builtin_params.py`, `builtin_stage.py`, `repulsive_*.py`, `warp_*.py`, `collision_{sdf,discs,frames,geom}.py`, `course_line.py`, `rng_kernels.py`, `rng_utils.py`) | **L0–L2b** (`_types`, `exec`, `results`, `ops`, `plugin`). Pure kernels only (`_inflate_warp` / `_inflate_warp_alloc` / `_run_pipeline` move to L4a `pipeline/_legacy_inflate.py`). Zero imports of `stages`, `pipeline`, `tools`, `course`, or facades. |
| **L2d** | Top-level public utility modules: `track_gen/checkpoints.py`, `track_gen/collision.py`, `track_gen/heightfield.py`, `track_gen/localize.py`, `track_gen/progress.py`, `track_gen/props.py` | **L0–L2c** (`_types`, `exec`, `results`, `ops`, `_kernels`). Eliminates 6 redundant 11–26 LOC re-export shims. |
| **L3** | `track_gen/stages/` (`_common.py`, `builtins.py`, `channels.py`, `commit.py`, `external.py`, `gates.py`, `params.py`, `randomize.py`, `repulsive.py`, `track.py`, `__init__.py`) | **L0–L2d**. Zero imports of `pipeline`, `tools`, `course`, or facades. |
| **L4a** | `track_gen/pipeline/` (`spec.py`, `producer.py`, `program.py`, `_binding.py`, `_legacy_inflate.py`, `_validate.py`, `_allocate.py`, `_compile.py`, `planner.py`, `presets.py`, `legacy.py`, `ingest.py`, `__init__.py`) | **L0–L3**. Strictly acyclic internally (see §5.3). Zero imports of `tools`, `course`, or facades. |
| **L4b** | `track_gen/tools/` (`_component.py`, `_adapters.py`, `__init__.py`) | **L0–L4a** (utilities, `_kernels`, `pipeline.program`, `pipeline.spec`). Zero imports of `course` or facades. |
| **L5** | `track_gen/_facades/` (`track_generator.py`, `gate_generator.py`, `__init__.py`)<br/>`track_gen/course.py`<br/>`track_gen/__init__.py` | **L0–L4b**. `track_gen/__init__.py` preserves exact `__all__` and lazy-import invariants. |
| **Test** | `track_gen/testing/` (conformance kit) | Orthogonal: may import **L0–L5** (never imported by L0–L5). |

> **Note on `track_gen/_experimental/`:** Unchanged in location/exclusion for this pass (it has zero incoming imports from `track_gen/`); excluded from the DAG check or verified to have zero incoming edges from L0–L5.

---

## 5. Specific Architectural Fixes & Contracts

### 5.1 Breaking All 9 Subpackage Cycles & 3 Module SCCs

Each cycle found in the audit is broken cleanly at its root cause:

1. **`exec ↔ ops` (1 edge):**
   - Move the core `fill` Warp kernels and `fill(ctx, arr, value)` function from `track_gen/ops/fill.py` into `track_gen/exec/_fill.py`.
   - `track_gen/exec/context.py` imports `fill` at top level from `._fill` (eliminating the deferred import).
   - `track_gen/ops/fill.py` re-exports `fill` (and its kernels if part of `ops`) from `..exec._fill`.

2. **`plugin ↔ stages` and `plugin → _src`:**
   - **Channels contract (`plugin/channels.py`):** Move `Channel`, `CHANNELS`, `SEED`, `FAIL`, `PERS`, `PER_CLASS`, `DOMAINS`, `PLUGIN_CHANNEL`, `REQUIRED_PORT`, `INTERPS`, `CARRIED_CATALOGUE`, `BUILTIN_FAIL_BITS`, `GATE_FAIL_BITS`, `PLUGIN_FAIL_BITS`, `ELEVATION_GATE_CHANNELS`, and all channel-name helper functions (`channel_domain`, `family_key`, `is_plugin_channel`, `required_port_domain`, `is_gate_channel`) from `track_gen/stages/channels.py` into `track_gen/plugin/channels.py`. Keep `track_gen/stages/channels.py` as a clean re-export module so every `track_gen.stages.*` public export remains intact.
   - **Gate ordering metadata (`plugin/stage.py` / `plugin/_registry.py`):** Move `_preferred(spec)`, `_orderings_of(spec, reg)`, and `_default_order(spec, reg)` (pure metadata helpers over `Stage.orderings`, `Stage.excluded_orderings`, `Stage.preferred`, and `reg.available("order")`) from `track_gen/stages/gates.py` into `track_gen/plugin/_registry.py` (or `plugin/stage.py`), re-exporting them if needed in `stages/gates.py`.
   - **Lazy built-in loading without upward static import:** `plugin/_registry.py` MUST NOT statically import `stages` or `_kernels`, and `import track_gen` MUST NOT import `track_gen.plugin` (preserving `tests/test_public_api.py`). Instead, `Registry` uses a single configured lazy bootstrap string `_BUILTIN_LOADER = "track_gen.stages.builtins:register"` loaded via `importlib.import_module` inside `_load_builtins()` on first registry lookup — mirroring how third-party entry points are loaded. `track_gen/stages/builtins.py` replaces `_src/builtin_plugins.py`.

3. **`_src.course ↔ tools` (4-module SCC):**
   - `track_gen/tools/_component.py:600` imported `Course` solely for `obj = producer.generator if isinstance(producer, Course) else producer`.
   - Replace with a lightweight private protocol/hook on `Course` (e.g., `Course` defines `_unwrap_producer_for_context(self)` returning `self.generator`, or a marker attribute checked via a small `Protocol` in `tools/_component.py` / `_types`). `tools/_component.py` NEVER imports `track_gen.course`.

4. **9-module SCC (`builtin_params`, `generator_binding`, `warp_generate_repulsive`, `pipeline.program`, `plugin._registry`, `stages`, `stages.gates`, `stages.params`, `stages.track`):**
   - Move `_DOMAIN_SCALE_REF = 4.9029` to `track_gen/ops/constants.py` (breaks `builtin_params → warp_generate_repulsive`).
   - Move `_outside_track_gen_stacklevel()` into `track_gen/_types/runtime.py` and deduplicate `tools/_component.py._user_stacklevel()` onto it (breaks `builtin_params → generator_binding` and `stages.params → generator_binding`).
   - Move `_LATCH_ALL` and `_LATCH_MASKED` kernels from `generator_binding.py` into `track_gen/ops/latch.py` (breaks `pipeline.program → generator_binding`).
   - Move `InputInfo` and `AttributeInfo` dataclasses into `track_gen/plugin/stage.py` (or `track_gen/pipeline/spec.py`, re-exported from `track_gen/pipeline/program.py` and `track_gen/pipeline/__init__.py`) so `_binding.py` does not import `program.py`.
   - Extract shared stage helpers (`_Builtin`, `_tables`, `_carry_ops`) from `stages/track.py` into `track_gen/stages/_common.py` (breaks `stages.gates → stages.track`).
   - Move `_GeneratorSlot` (which wraps `_StageGenerator` and `GeneratorSpec`) out of `stages/track.py` into `track_gen/pipeline/_binding.py` (breaks `stages.track → generator_binding`).
   - Move `stages.params` (`_FlatParams` dependency) cleanly: `_FlatParams` lives in `_kernels/builtin_params.py` (L2c), so `stages/params.py` (L3) imports it downward with no cycle.

5. **`_types` / `runtime` / `results` / `seeds` cleanup:**
   - Move `check_array` (currently in `ops/check.py` and re-imported by `_src/runtime.py` as `_check_arr`) and the `"<package>.<name>"` attribute-key regex check into `track_gen/_types/runtime.py` (**L0**) with `ops/check.py` re-exporting `check_array` — eliminates `_types → ops` and `results → stages.channels`.
   - Split `_src/types.py` (1,945 LOC) cleanly by true dependency layer:
     - **L0 (`track_gen/_types/`):** `configs.py` (`TrackGenConfig`, `GateGenConfig`), `layout.py` (`Layout` and pure layout/device formatting helpers), `runtime.py` (`check_array`, `_outside_track_gen_stacklevel`, attribute-key check), `__init__.py`. Zero `track_gen.*` imports.
     - **L1b (`track_gen/results.py`):** `Track`, `GateSequence`, `Centerline`, `_MEMBER_SCHEMA`, `_validate_against`, `_refuse_capture`, `_copy_from`, `_clone`, `_alloc`, importing **L0** (`_types`) and **L1a** (`exec`) at top level (re-exporting `Layout` from `_types`).
   - Split PR9 reference composition helpers (`_Scratch`, `_registered_generator_spec`, `_reject_stage_class`, `_inflate_warp_alloc`, `_inflate_warp`, `_run_pipeline`) out of `_src/warp_pipeline.py` into **L4a** `track_gen/pipeline/_legacy_inflate.py` (zero production callers inside `track_gen/`; test callers updated), leaving pure Warp kernels in **L2c** `track_gen/_kernels/warp_pipeline.py` with zero `pipeline`/`plugin` imports.

---

### 5.2 Generalizing the 6-File Repulsive Backdoor

Replace all hardcoded `"gen.repulsive.barriers"`, `RepulsiveBarriers`, and `b._repulsive_half_width` plumbing with private built-in extension hooks (keeping the public third-party `track_gen.plugin` API surface, `API_VERSION`, `registry.available("validity")`, `DOMAINS`, and `PLUGIN_CHANNEL` 100% unchanged):

1. **Private `@wp.struct` generator channel hook (`Stage._private_channels`):**
   - Add a private class attribute on `Stage`: `_private_channels: ClassVar[Mapping[str, tuple[object, str]]] = MappingProxyType({})` mapping channel name → `(dtype, per)` (only permitted for built-in stages).
   - `Repulsive` declares `_private_channels = MappingProxyType({"gen.repulsive.barriers": (RepulsiveBarriers, "env")})` and writes `"barriers": "gen.repulsive.barriers"` as a normal channel.
   - `plugin/stage.py` and `plugin/channels.py` inspect `cls._private_channels` generically instead of importing `RepulsiveBarriers` or hardcoding `"gen.repulsive.barriers"`.

2. **Built-in post-validity stage & declarative contract (`kind="post_validity"`, `Stage._required_post_validity`, `Stage._post_validity_contract`):**
   - Extract Repulsive's finished-road clearance check out of `ValidityDefault` into its own built-in stage `RepulsiveBarriersValidity(Stage)` in `track_gen/stages/repulsive.py`, registered in the **private built-in catalogue** (`track_gen/stages/__init__.py`) under a built-in-only kind `kind = "post_validity"`, `name = "repulsive_barriers"` (NOT in `OPEN_KINDS` and NOT in public `registry.available("validity")`, keeping `tests/test_conformance.py::test_every_builtin_stage_passes_check_stage` and public registry discovery completely unaffected).
   - Add an out-of-place variant `_finished_band_validity_oop_k` / `finished_band_validity_out_of_place` in `_kernels/repulsive_clearance.py` taking `(outer, inner, count, barriers, stride, valid_in, fail_in, valid_out, fail_out)` (`fail_out[e] = fail_in[e] | own; valid_out[e] = 0 if own != 0 else valid_in[e]`, keeping the existing `finished_band_validity_inplace` helper only if any unit test calls it directly).
   - `RepulsiveBarriersValidity` declares `reads={"outer": "band.outer2", "inner": "band.inner2", "count": "cl.count", "barriers": "gen.repulsive.barriers", "valid": "track.valid", "fail": "valid.fail"}` and `writes={"valid": "track.valid", "fail": "valid.fail"}`, reserving `{"repulsive_disc": 8, "repulsive_wall": 9}`. Because it writes BOTH `track.valid` and `valid.fail` as the final writer of both channels, `_export_sources` exports `track.valid` directly with **zero extra `_derive_valid_k` launch**, identical launch count, and byte-identical `Track.valid` / `Track.fail_mask` / `Track.fail_bits`.
   - Define a small frozen dataclass `_PostValidityContract` in `plugin/stage.py` covering **all five** existing planner invariants declaratively:
     - `required_channel: str` (e.g., `"gen.repulsive.barriers"`),
     - `single_writer_channel: bool = True` (`len(writers[required_channel]) == 1`),
     - `locked_read_ports: Mapping[str, str]` (`{"outer": "band.outer2", "inner": "band.inner2", "count": "cl.count", "barriers": "gen.repulsive.barriers"}`),
     - `frozen_channels_after: frozenset[str]` (`frozenset({"cl.xy", "cl.count", "cl.half_width", "band.outer2", "band.inner2"})`),
     - `required_lift_sources: Mapping[str, tuple[str, str]]` (`{"track.outer": ("outer", "band.outer2"), "track.inner": ("inner", "band.inner2")}`).
   - `Repulsive` declares `_required_post_validity: ClassVar[tuple[tuple[str, str], ...]] = (("post_validity", "repulsive_barriers"),)` (track pipelines only — skipped when `gate=True` so `presets.gates(generator="repulsive", ...)` is unaffected).
   - `presets.track` and `legacy.to_pipeline_spec` append any `_required_post_validity` refs right after the last `validity` stage (before `lift`), deduplicating if already present. `presets.gates` does not append them.
   - `pipeline/_validate.py` enforces `_required_post_validity` and `_post_validity_contract` generically for any generator/post-validity stage, formatting error messages with `{_label(gen_slot.ref)}` (e.g. `generator.repulsive`) — zero Repulsive imports or string literals in `plugin/`, `pipeline/`, or `stages/track.py`!
   - Update the 4 internal-implementation assertions in `tests/test_repulsive_clearance_pipeline.py` (3 `PlanError` regexes that matched hardcoded `"Repulsive..."` wording and `builder._repulsive_half_width == 0.1` → `builder._plan_hint("constant_half_width") == 0.1`), plus keep coverage for omitting validity/post_validity, rewiring ports, mutating geometry after validity, spoofing the barrier channel, and rewiring lift.

3. **Clean read-only `StageBuilder._plan_hint(name, default=None)`:**
   - Replace `b._repulsive_half_width = float(...)` monkey-patching with a read-only mapping `plan_hints: Mapping[str, Any]` passed into `StageBuilder` by the planner (populating `"constant_half_width": float(...)` generically whenever the final pre-validity writer of `cl.half_width` is a constant-width stage).
   - `Repulsive.build(b, p)` calls `b._plan_hint("constant_half_width", 0.0)`. Zero Repulsive references in `_binding.py` or `planner.py`.

---

### 5.3 Decomposing `track_gen/pipeline/planner.py` (2,091 LOC)

Split `planner.py` into a clean, strictly acyclic internal pipeline compilation chain:

```
spec.py  (BatchSpec, StageRef, PipelineSpec)
   │
   ├──► _binding.py        (GeneratorBinding, _StageGenerator, _GeneratorSlot, bind_generator, param_table)
   ├──► _legacy_inflate.py (PR9 reference helpers: _Scratch, _inflate_warp_alloc, _inflate_warp, _run_pipeline; imports _binding)
   ├──► _validate.py       (PlanError, _Slot, spec shape/topology/capacity/channel/agreement/post-validity checks)
   ├──► legacy.py          (to_pipeline_spec, to_gate_pipeline_spec, generator_config, gate_generator_config)
   │       └─ imports _binding, _validate (NEVER planner!)
   ├──► _allocate.py       (_Plan, _Family, _Carry, _StagePlan, out= overlap registry, buffer allocation)
   ├──► _compile.py        (_build: runs Stage.build, wires commit/segments/Program)
   └──► planner.py         (public facade: PlanError, build() -> binds via legacy + runs _validate/_allocate/_compile)
```

Verify acyclicity: `spec → {_binding, _validate} → {_legacy_inflate, legacy} → _allocate → _compile → planner`. Zero back-edges. Every module stays ~300–550 LOC with clear ownership and top-level imports instead of 68 `# noqa: PLC0415` deferrals.

---

### 5.4 Machine-Enforced CI Architecture Gate (`tests/test_architecture_dag.py`)

Add a fast (< 0.5 s, pure `ast`, CPU-only, runs in every CI lane) unit test suite `tests/test_architecture_dag.py` enforcing:
1. **Zero subpackage cycles** across `track_gen/` (all runtime imports, including function-local imports; `if TYPE_CHECKING:` excluded).
2. **Zero module-level SCCs** of size > 1 across `track_gen/`.
3. **Strict layer-matrix compliance:** Every module maps to a layer in `L0`–`L5` (or `testing`), and every runtime import targets a strictly allowed lower layer/tier. Any new subpackage or file must belong to a declared layer.
4. **No `track_gen._src` resurrection:** Fails if `track_gen/_src` exists or if any file in `track_gen/` or `tests/` imports `track_gen._src`.
5. **No Repulsive leakage into generic layers:** Fails if `plugin/`, `pipeline/`, or `stages/track.py` references `repulsive` or `RepulsiveBarriers`.
6. **Deferred-import (`# noqa: PLC0415`) budget:** Only an explicit, tiny allowlist of genuinely lazy imports is permitted (e.g., optional `torch`, Warp private internals in `exec/_compat.py`, lazy `testing` imports, and `Registry._load_builtins`), preventing cycle workarounds from re-accumulating.

---

## 6. Verification & Execution Strategy

- **Workspace isolation:** All implementation work happens in a dedicated git worktree branched off `v3` (`b920c7f3`), e.g., branch `refactor/0.4-layered-dag` at `.worktrees/0.4-layered-dag`, leaving `main` and `v3` / PR #4 untouched.
- **CPU & CUDA validation (DGX Spark):**
  - **Local CPU (`uv` / Python ≥3.10):** Run targeted + full CPU `pytest` suite after each batch, including `tests/test_public_api.py`, `tests/test_architecture_dag.py`, Repulsive tests, conformance tests, and doc tests.
  - **Remote CUDA on DGX Spark (`spark-home` / `spark-tailscale`):** Validate CUDA kernels, CUDA graph capture/replay (`GraphRunner`), byte-exact golden outputs, and Repulsive / stage / planner / facade CUDA tests on the Spark GPU (both as a baseline snapshot on `v3` if needed and against the refactored worktree before completion).
- **Incremental, independently verifiable commits:**
  1. **Batch 1 — L0 `_types/`, L1a `exec/_fill.py`, L1b `results.py`:** Break `exec ↔ ops`, extract L0 `_types/` (`configs.py`, `layout.py`, `runtime.py`), and house `Track`/`GateSequence`/`Centerline`/`_refuse_capture` directly in L1b `track_gen/results.py`.
  2. **Batch 2 — `plugin/` & `stages/` decoupling:** Move `channels.py` and ordering metadata to `plugin/`, switch `Registry._load_builtins` to lazy `importlib` hook, extract `stages/_common.py`, move latch kernels to `ops/latch.py`, move `_DOMAIN_SCALE_REF` to `ops/constants.py`.
  3. **Batch 3 — Repulsive generalization:** Add private built-in hooks (`_private_channels`, `_required_post_validity`, `_post_validity_contract`, `StageBuilder._plan_hint`), add out-of-place `_finished_band_validity_oop_k`, add `stages/repulsive.py` (`kind="post_validity"`, `name="repulsive_barriers"` in private catalogue), remove all 6 Repulsive special cases, and update the 4 internal assertions in `tests/test_repulsive_clearance_pipeline.py`.
  4. **Batch 4 — `pipeline/` decomposition & `tools ↔ course` break:** Move `generator_binding` to `pipeline/_binding.py`, extract PR9 `_inflate_warp` helpers to `pipeline/_legacy_inflate.py`, split `planner.py` into `_validate.py`/`_allocate.py`/`_compile.py`, break `tools._component → Course` and `legacy ↔ planner`.
  5. **Batch 5 — Eliminate `_src/` completely:** Promote utilities (`checkpoints`, `collision`, `heightfield`, `localize`, `progress`, `props`) and `course.py` into their public modules, move pure kernels into `_kernels/`, move `TrackGenerator`/`GateGenerator` into `_facades/`, delete `_src/`, and update all internal/test/doc/viz/benchmark imports.
  6. **Batch 6 — CI architecture gate & full CPU + Spark CUDA verification:** Add `tests/test_architecture_dag.py`, clean up unnecessary `# noqa: PLC0415` deferred imports, run full local CPU pytest suite, and run CUDA + CUDA-graph + Repulsive + golden parity tests on DGX Spark.

---

## 7. Open Decisions Left to Builder

- Exact internal helper names inside `pipeline/_validate.py`, `_allocate.py`, and `_compile.py` (as long as `track_gen.pipeline.__all__` and `PlanError`/`build` remain unchanged).
- Whether `track_gen/testing/conformance.py` and `track_gen/testing/components.py` keep lazy imports of `TrackGenerator`/`GateGenerator` inside check functions (acceptable in the orthogonal `testing` layer to preserve fast `import track_gen.testing`).
- Whether `docs/` and `tests/test_public_api.py` internal-module-name assertions (like `'track_gen._src.warp_generate_gates' in sys.modules`) are updated directly to `'track_gen._kernels.warp_generate_gates'` (yes — these assert lazy loading of built-in gate modules, not the `_src` folder name).
