# TrackGen `v3` (0.3.0 / PR #4) Architectural Audit

- **Audited commit:** `b920c7f3` (`v3` / TrackGen `0.3.0`)
- **PR:** [AntoineRichard/TrackGen#4](https://github.com/AntoineRichard/TrackGen/pull/4)
- **Date:** 2026-12-13
- **Follow-up modularity spec:** `docs/superpowers/specs/2026-12-13-modularity-layered-dag-design.md`

---

Here is an architectural study of [PR #4 (`v3` → `main`, `b920c7f3`, TrackGen 0.3.0)](https://github.com/AntoineRichard/TrackGen/pull/4), evaluated through the **`reduce-architecture-entropy`** lens (single source of truth, canonical implementations, deep modules, acyclic boundaries, deletion over accumulation, and machine-enforceable constraints) across your four focus areas: **Modularity, Correctness, Graphability, and Code Quality**.

> **Scope note:** `origin/main` (`8b9ab2be`, v0.2.0) already landed the v2 library-readiness refactor (PR #3), which introduced `exec`, `ops`, `plugin`, `pipeline`, `stages`, `tools`, `results`, `seeds`, and `testing`. PR #4 (`v3`, 85 commits) builds 0.3.0 on top of it: removing legacy surfaces, switching built-ins to hashed RNG keys, defaulting `on_invalid="poison"`, freezing configs, repairing the Repulsive solver, and rebuilding docs/benchmarks. The study below evaluates the **resulting 46,759 LOC (`track_gen/`, 111 Python files) architecture at PR #4 HEAD**.

---

## Executive Verdict

| Dimension | Grade | Core Assessment |
| :--- | :---: | :--- |
| **Graphability** | **A−** | Best-in-class Warp/CUDA-graph engineering (`LaunchContext`, single `wp.launch` choke point, `exec/_compat.py`, 3-tier `STATIC`/`BOUNDED`/`HOST` capture, torch capture-id safety). **Major exception:** Repulsive's unrolled parallel trial loops emit **~45,550 kernel launches / graph nodes** per default graph. |
| **Correctness** | **B+** | Strong mathematical rigor in the Repulsive FP64 convex-hull clearance repair, bit-exact hashed RNG twins, fail-closed `on_invalid="poison"`, and atomic `Course.bind()`. Soft spots: duplicated width/gate kernels (divergence hazard), a NaN-clamp mismatch in Repulsive's margin kernel, and `BUILTIN_FAIL_BITS` drift on bits 8–9. |
| **Modularity** | **C** | The *conceptual* architecture (channel DAG + Stage plugins + Component adapters + Course) is sound, but the *physical* module graph is heavily inverted: `_src` (44.3% of LOC) mixes leaf kernels with top-level facades, creating **9 bidirectional subpackage cycles**, **3 module-level SCCs**, **227 deferred imports (`PLC0415`)**, and a **6-file Repulsive backdoor** tunneling through generic layers. |
| **Code Quality** | **C+** | High runtime discipline and an impressive conformance kit (`track_gen/testing/`), weighed down by massive evolutionary residue: a **dead parallel inflation pipeline** (~770 LOC in `warp_pipeline.py` + `pipeline/legacy.py`), **1,939 LOC of unused `rng_kernels.py`/`PerEnvSeededRNG` samplers**, **4 overlapping config surfaces**, and 8 god-files > 1,300 LOC. |

---

## Architecture Diagrams

### 1. Current Architecture at PR #4 HEAD (`b920c7f3` — 46,759 LOC)

Red dashed edges mark **bidirectional subpackage cycles** (9 pairs) and the **Repulsive cross-layer tunnel**.

```mermaid
flowchart TB
    subgraph PublicSurface["Top-Level Shims & Public Entrypoints (~480 LOC)"]
        INIT["track_gen/__init__.py + 7 thin shims<br/>(course, collision, localize, props, checkpoints, progress, heightfield)"]
    end

    subgraph RuntimeCore["Execution, Primitives & Interop"]
        EXEC["exec/ (1,957 LOC)<br/>LaunchContext · GraphRunner · HostOps · _compat"]
        OPS["ops/ (2,948 LOC)<br/>resample · geometry · rng · hash · fill"]
        INTEROP["interop/torch.py (240 LOC)<br/>registered() · retain()"]
        SEEDS["seeds.py (381 LOC)<br/>SeedState · effective_seed"]
        RESULTS["results.py (311 LOC)<br/>Layout · Protocols"]
    end

    subgraph PipelineEngine["Plugin, Stage & Pipeline Engine (~12,104 LOC)"]
        PLUGIN["plugin/ (3,349 LOC)<br/>Stage · StageBuilder · Params · Registry"]
        STAGES["stages/ (3,591 LOC)<br/>track · gates · commit · channels · params"]
        PIPELINE["pipeline/ (5,164 LOC)<br/>planner (2,091) · presets (1,050) · program · legacy"]
    end

    subgraph Composition["Composition & Conformance"]
        TOOLS["tools/ (1,452 LOC)<br/>Component · ComponentContext · 10 Adapters"]
        TESTING["testing/ (5,658 LOC)<br/>conformance (2,345) · components (1,435) · contract · trace"]
    end

    subgraph GravityWell["_src/ Gravitational Center (43 files · 20,737 LOC · 44.3%)"]
        SRC_TYPES["Leaf Types & Runtime<br/>types.py (1,945) · runtime.py"]
        SRC_KERNELS["Warp Kernels & Generators<br/>6 generators · repulsive_* (2,193) · warp_pipeline (1,323)<br/>warp_relax · warp_width (618) · warp_gate · rng_kernels (1,642)"]
        SRC_UTILS["Utilities<br/>collision_* · localize · heightfield · progress · checkpoints · props"]
        SRC_FACADES["High-Level Facades (Layer Inversion!)<br/>course.py (1,941) · track_generator · gate_generator<br/>generator_binding · builtin_params (804)"]
    end

    INIT --> SRC_FACADES
    INIT --> RESULTS
    INIT --> TOOLS

    INTEROP --> EXEC
    OPS --> EXEC
    EXEC -. "cycle: ops.fill" .-> OPS

    %% Bidirectional cycles around _src
    PIPELINE <-->|"9 fwd / 17 bwd (SCC)"| SRC_FACADES
    PLUGIN <-->|"SCC (9-mod loop)"| STAGES
    STAGES <-->|"5 fwd / 14 bwd (SCC)"| SRC_KERNELS
    PLUGIN <-->|"RepulsiveBarriers leak!"| SRC_KERNELS
    TOOLS <-->|"4-mod SCC (course <-> tools)"| SRC_FACADES
    TOOLS --> SRC_UTILS
    EXEC <-->|"runtime + ops"| SRC_TYPES
    SEEDS <--> SRC_TYPES
    RESULTS <--> SRC_TYPES
    PIPELINE --> STAGES
    PIPELINE --> PLUGIN
    PIPELINE --> SEEDS
    PIPELINE --> RESULTS
    TESTING --> PIPELINE
    TESTING --> TOOLS
    TESTING --> EXEC

    linkStyle 4,5,6,7,8,9,11,12,13 stroke:#d9534f,stroke-width:2px,stroke-dasharray:5 4
```

### 2. Recommended Target Architecture (Strict Acyclic DAG)

Splitting `_src/` into its three true architectural strata (**`core/`** leaf types, **`kernels/`** pure Warp compute, and **`facades/`** user-facing orchestration) eliminates all 9 package cycles and ~200+ deferred imports.

```mermaid
flowchart TB
    L5["Layer 5 · Orchestration & Facades<br/>course/ (Course, CourseConfig) · generators/ (TrackGenerator, GateGenerator)"]
    L4["Layer 4 · Composition & Pipeline Compilation<br/>pipeline/ (planner, program, presets, spec) · tools/ (Component, Adapters)"]
    L3["Layer 3 · Built-in Stages & Generators<br/>stages/ (track, gates, commit, channels) · builtin_generators/ (6 generators + unified width/relax)"]
    L2["Layer 2 · Extension Contracts & Ops<br/>plugin/ (Stage, StageBuilder, Params, Registry — zero _src imports)<br/>ops/ (resample, geometry, rng, hash, fill) · utilities/ (collision, localize, heightfield, progress, checkpoints, props)"]
    L1["Layer 1 · Execution & State Primitives<br/>exec/ (LaunchContext, GraphRunner, HostOps, _compat) · interop/torch · seeds"]
    L0["Layer 0 · Dependency-Free Domain Types<br/>types/ (Layout, Track, GateSequence, Protocols, Base Configs) · runtime"]
    TEST["Orthogonal · Conformance & Architecture Gates<br/>testing/ (conformance, capture, contract) + CI import-layer DAG linter"]

    L5 --> L4
    L4 --> L3
    L4 --> L2
    L3 --> L2
    L2 --> L1
    L1 --> L0
    L3 --> L0
    TEST -. "verifies contracts & DAG" .-> L5
```

---

## Detailed Study

### 1. Modularity

**What works well**
- **Clean conceptual abstractions:** The separation into `Stage` (pipeline steps over typed channels), `Program` (compiled fixed-shape execution plan), `Component` (downstream sim consumers like collision/progress/localizer with topological dependency ordering), and `Course` (composition root) is a very strong mental model for GPU-batched RL environments.
- **Explicit public protocols:** `HasCenterline`, `HasBand`, `HasGates`, `HasValidity`, `HasGeneration` in `track_gen/results.py` cleanly decouple utilities from concrete result classes.

**Architectural entropy & structural flaws**
1. **`_src/` is a 20,737 LOC (44.3%) layer-inversion black hole.**
   Because `_src/` contains **both** Layer-0 leaf dataclasses (`types.py`, `runtime.py`), Layer-2 Warp kernels (`warp_generate*.py`, `collision*.py`), **and** Layer-5 facades (`course.py`, `track_generator.py`, `gate_generator.py`, `generator_binding.py`), every middle layer imports `_src` *and* `_src` imports every middle layer. Static AST analysis shows:
   - **9 bidirectional subpackage cycles:** `_src ↔ pipeline`, `_src ↔ tools`, `_src ↔ seeds`, `_src ↔ exec`, `_src ↔ plugin`, `_src ↔ stages`, `_src ↔ results`, `exec ↔ ops`, `plugin ↔ stages`.
   - **3 module-level circular SCCs:**
     - **9-module cycle:** `_src.builtin_params` ↔ `_src.generator_binding` ↔ `_src.warp_generate_repulsive` ↔ `pipeline.program` ↔ `plugin._registry` ↔ `stages` ↔ `stages.gates` ↔ `stages.params` ↔ `stages.track`
     - **4-module cycle:** `_src.course` ↔ `tools` ↔ `tools._adapters` ↔ `tools._component`
     - **2-module cycle:** `pipeline.legacy` ↔ `pipeline.planner`
   - **227 `# noqa: PLC0415` deferred function-local imports across 29 files** (68 in `pipeline/planner.py` alone, 24 in `pipeline/legacy.py`, 15 in `pipeline/presets.py`) exist primarily to work around these cycles at import time.

2. **Repulsive punches a generator-specific tunnel through 6 files / 5 packages.**
   Instead of using general `Stage` contracts, PR #4's Repulsive finished-road certification leaks across every generic layer:
   - `track_gen/plugin/stage.py:65, 75` — generic plugin framework directly imports `RepulsiveBarriers` from `_src.repulsive_clearance` and hardcodes `"gen.repulsive.barriers"`.
   - `track_gen/stages/channels.py:32, 112` — hardcodes `"gen.repulsive.barriers"` into `CHANNELS`.
   - `track_gen/pipeline/planner.py:501, 1029–1069` — `_check_repulsive_clearance` hardcodes Repulsive topology rules and mutates `_gen_slot(slots).instance.repulsive_half_width`.
   - `track_gen/_src/generator_binding.py:367` — monkey-patches `b._repulsive_half_width = float(...)` directly onto `StageBuilder`.
   - `track_gen/stages/track.py:175, 642–666` — special-cases `"gen.repulsive.barriers"` in both `_GeneratorSlot` and `ValidityDefault`.
   - `track_gen/_src/warp_generate_repulsive.py:1107` — reads the smuggled `getattr(b, "_repulsive_half_width", 0.0)`.
   
   *Root cause:* `Stage` lacks general mechanisms for (a) `@wp.struct` plugin channels, (b) declaring a mandatory post-validity check, and (c) reading a static planning hint from another stage.

3. **Four overlapping configuration surfaces (Single Source of Truth violation).**
   - Flat 86-field `TrackGenConfig` / `GateGenConfig` (`_src/types.py`, 1,945 LOC) carrying knobs for all 6 generators at once.
   - Typed per-generator `Params` + `_FlatParams` reconciliation bridge (`_src/builtin_params.py` 804 LOC + `generator_binding.py` 426 LOC + `pipeline/legacy.py` 476 LOC) maintaining dual `user_config` and `run_config` snapshots.
   - `PipelineSpec` + `presets.track()` / `presets.gates()` (`pipeline/presets.py`, 1,050 LOC).
   - `CourseConfig` vs `Course.track()` / `Course.gates()` / `Course(producer, components)` (`_src/course.py`, 1,941 LOC).
   Adding or changing a single generator parameter requires synchronized edits across up to 5 files (violating *Locality of Change*).

---

### 2. Correctness

**What works well**
- **Repulsive clearance math (`_src/repulsive_clearance.py`) is genuinely rigorous:** FP64 relative-offset projection (`wp.vec2d(a) - wp.vec2d(c)`) prevents float32 catastrophic cancellation, and certifying the 4-vertex convex hull of every swept/ruled road cell (`swept_segment_disc_clear` / `road_cell_disc_clear`) conservatively catches folded/concave cells.
- **Hashed RNG keying (`ops/hash.py`, `ops/rng.py`, `seeds.py`):** MurmurHash3 `fmix32` bijection with bit-exact host twins (`hash32_host`, `init_host`, `effective_seed`) gives clean per-env/per-stage independence and deterministic replay.
- **Fail-closed `on_invalid="poison"` (`stages/commit.py`):** Invalid envs reliably exit with `count=0`, NaN geometry, and preserved `fail_mask`/`truncated` diagnostics. Masked commit holds/restores unmasked rows bit-for-bit without relying on floating-point determinism.
- **Automatic spacing (`TrackGenConfig.spacing=None` + `resolved_spacing`):** Properly tracks `0.6 * half_width` across `dataclasses.replace(cfg, half_width=...)`.
- **Atomic `Course.bind()` (`_src/course.py:1329–1346`):** Rolls back partial rebinds and restores `_recorded` probes if a component's `on_bind` raises.

**Correctness risks & subtle bugs**
1. **NaN-clamp inconsistency in `_clearance_margin_k` (`track_gen/_src/warp_generate_repulsive.py:878`):**
   `_copy_sized_k` (`:892`) and `publish_barriers_k` (`repulsive_clearance.py:125`) deliberately avoid `wp.clamp` and use comparison-based `wp.where` specifically to preserve NaN propagation (`# Match the geometry copy's comparison clamp, including NaN propagation`). However, `_clearance_margin_k` calls `wp.clamp(size[e], _C_SIZE_LO, _C_SIZE_HI)`, which absorbs NaN on IEEE `fminf`/`fmaxf` into a finite bound. (`_finished_band_validity_k` still fails closed via `wall_bad = 1`, so invalid tracks do not slip through, but the solver margin for NaN-sized envs diverges from the stated contract.)
2. **`BUILTIN_FAIL_BITS` SSOT drift (`stages/channels.py:71` vs `repulsive_clearance.py:174` vs `stages/track.py:660`):**
   `track_gen.pipeline.BUILTIN_FAIL_BITS` lists only bits `0–7` and its docstring states bits `8–15` are reserved for future checks. Meanwhile `repulsive_clearance.py:174` hardcodes `(disc_bad << 8) | (wall_bad << 9)`, and `ValidityDefault.build()` dynamically registers `{"repulsive_disc": 8, "repulsive_wall": 9}` only when Repulsive is active. Callers inspecting `BUILTIN_FAIL_BITS` instead of `track.fail_bits` will fail to decode bits 8–9.
3. **Duplicated scalar vs. variable-width kernels (divergence risk):**
   `track_gen/_src/warp_width.py` (618 LOC) duplicates the entire XPBD solver, separation cache, border offset, and validity kernel suite from `warp_relax.py` + `warp_pipeline.py` (`_band_l0_w_k`, `_step_w_kernel`, `_build_sep_cache_w_kernel`, `_step_cached_w_kernel`, `_offset_build_w_k`, `_offset_assign_w_k`, `_validity_w_k`) purely to preserve bit-exact 0.2.0.dev3 scalar-argument rounding. `warp_gate.py` similarly duplicates `_finalize_frame_k`/`_finalize_frame_dyn_k` and `_finalize_validity_k`/`_finalize_validity_bars_k`. Future bug fixes to one twin can easily miss the other.
4. **Mutating frozen configs via `object.__setattr__` (`generator_binding.py:136, 161, 177`):**
   PR #4 froze `TrackGenConfig`/`GateGenConfig`, yet `generator_binding.py` still deep-copies them (`_snapshot_config`) and bypasses immutability with `object.__setattr__` instead of `dataclasses.replace`, which also skips `__post_init__` invariant re-checks.
5. **Transient overwrite during masked regeneration (`stages/commit.py:16–20`):**
   Well-documented, but worth flagging for multi-stream RL setups: masked regen temporarily overwrites unmasked env rows during pipeline execution before `_commit_k` restores them, so any consumer on another stream without an explicit event dependency can observe transient/poisoned geometry.

---

### 3. Graphability

**What works well (genuinely impressive)**
- **Single emission choke point:** Literally **1 production `wp.launch` site** in the entire library (`track_gen/exec/context.py`), zero hot-path `wp.synchronize`, zero hot-path allocations in all 10 utilities (`collision*`, `localize` with `out=`, `heightfield`, `progress`, `checkpoints`, `props`, `course_line`).
- **Warp-internals quarantine (`exec/_compat.py`, 284 LOC):** All private Warp runtime hooks are isolated in one defensive module.
- **Thoughtful PyTorch interop (`interop/torch.py`):** Properly handles `wp.stream_from_torch` non-refcounted handle unregistration (`_TORCH_WRAPPERS`), graph lifetime retention (`retain` / `_compat.anchor`), and PyTorch caching-allocator capture-id invalidation under `wp.capture_if` (`conditional=False` default, explicit opt-in).
- **Verified nested `wp.capture_if`:** `Course.regenerate(mask=...)` wrapping `Repulsive` (`bounded_loop`) nests CUDA conditional nodes cleanly and is verified on CUDA (`test_course_masked_regeneration_nests_repulsive_windows`).
- **Rebind-after-capture protection:** `RebindAfterCaptureWarning` catches stale-pointer bugs when callers rebind after recording `step()`.

**Graphability bottlenecks & hazards**
1. **Repulsive CUDA graph node explosion (~45,550+ nodes per graph).**
   In `track_gen/_src/warp_generate_repulsive.py:797–798`, default parameters (`grow_mult_max=3.0`, `ratchet_rate=0.012`, `settle_iters=40`) yield `n_ratchet = 93` and **`n_iters = 189`**. Inside each iteration (`_generate_repulsive` + `repulsive_parallel_proposals.py:392, 427`):
   - Base iteration kernels: **16 launches**
   - `accept_shape_inplace`: 4 setup + **`24 × 7` (= 168)** unrolled Armijo trial launches + 1 finish = **173 launches**
   - `grow_feasible_inplace`: 3 setup + **`16 × 3` (= 48)** unrolled expansion trial launches + 1 finish = **52 launches**
   - **Total: ~241 kernel launches / iteration × 189 iterations ≈ 45,550+ kernel launches** (plus periodic resamples & stall checks).
   
   Even when all envs accept on Armijo trial 0 of 24, trials 1–23 still emit **161 no-op kernel launches every iteration** (~30,400 wasted graph nodes in `accept_shape_inplace` alone, plus ~8,500 in `grow_feasible_inplace`). This causes heavy CUDA graph capture/instantiation overhead and brutal CPU/eager/unconditional runtime (directly explaining PR #4's 1-env doc snippet workaround and 45-minute CPU CI timeout).

2. **Unbounded pointer-key churn in `GraphRunner` (`exec/runner.py:78, 417`):**
   Self-graphs for masked calls are keyed by `(advance, int(mask.ptr))` with a hard cap `MAX_KEYED_GRAPHS = 16` and no weakref/LRU eviction. If a caller passes ephemeral mask tensors (e.g., `torch.tensor(...)` slices), the 16 slots fill permanently with dead-pointer graphs and every future call silently falls back to eager execution (with a one-time warning).

3. **Unconditional 107 MB commit hold buffer & O(E) masked regeneration cost (`stages/commit.py:36`):**
   Every track `Program` allocates a full held copy of `Track` (~68 B/pt + 24 B/env ≈ **107 MB at `E=4096, N_max=384`**) even when `mask=` is never used. And regenerating 1 finished env still runs the full `E`-env pipeline + 2 full-batch memory copies. (Fine for cheap generators like Bezier/Polar; very expensive for Repulsive in episodic RL.)

4. **Segmented execution dead-end in `Course` (`_src/course.py:1551`):**
   `Program` and `GraphRunner` implement full `HOST`-stage segmentation (`Segment`, `_SegmentedBody`, `_run_segmented`, `_capture_parts`), yet `Course` refuses to segment and runs the entire regeneration eagerly whenever its producer has a `HOST` stage.

---

### 4. Code Quality

**What works well**
- **Machine-enforceable runtime contracts (`track_gen/testing/`, 5,658 LOC):** `no_host_sync`, `no_allocation`, `stream_explicit`, `assert_caller_capturable`, `check_generator`, `check_stage`, and `check_component` are a gold standard for plugin contract enforcement.
- **Zero-dependency core:** Pure `numpy` + `warp-lang>=1.18,<2`; `torch` and `scipy` are cleanly kept out of runtime dependencies.

**Entropy, dead code & maintainability debt**
1. **Dead parallel track pipeline kept alive for tests (~770 LOC):**
   `track_gen/_src/warp_pipeline.py:599–1323` still retains `RelaxScratch`, `InflateScratch`, `_Scratch`, `_inflate_warp_alloc`, and `_inflate_warp` (725 LOC), and `track_gen/pipeline/legacy.py:430–476` builds `_scratch_view(program)` on **every `TrackGenerator.__init__`** (`track_generator.py:263`) — purely to alias buffers for the frozen PR9 snapshot in `tests/_reference_generators/`.
2. **1,939 LOC of unused `PerEnvSeededRNG` sampling kernels (`_src/rng_kernels.py` 1,642 LOC + `rng_utils.py` 297 LOC):**
   Now that PR #4 moved all built-in generators and stages to `ops/rng.py` (52 LOC) + `seeds.py` (381 LOC), **zero production modules** call any distribution sampler in `rng_kernels.py` (the only caller in the repo is `_experimental/checkpoint_proto.py`!). Yet 1,642 LOC of 6× copy-pasted 1D/2D/3D single+tensorized Poisson/Normal/Quaternion/Uniform/Sign Warp kernels remain in the shipped library just to back `PerEnvSeededRNG`'s seed container.
3. **8 god-files > 1,300 LOC:**
   `testing/conformance.py` (2,345), `pipeline/planner.py` (2,091), `_src/types.py` (1,945), `_src/course.py` (1,941), `_src/rng_kernels.py` (1,642), `testing/components.py` (1,435), `plugin/stage.py` (1,358), `_src/warp_pipeline.py` (1,323). Together these 8 files represent **30.6% of the entire library**.
4. **Copy-pasted boilerplate & residue:**
   - Identical 17-line host perimeter loops duplicated in `checkpoints.py:229` (`_readback_max_checkpoints`) and `props.py:362` (`_derive_max_props`).
   - `Track` allocation duplicated in 3 places (`types.py`, `stages/track.py:110`, `warp_pipeline.py:854, 1129`).
   - `161` `roadmap PR\d+` archaeology comments across 44 files, `142` `legacy` references across 39 files, and `track_gen/_experimental/` (813 LOC + markdown reports) still living inside `track_gen/`.
   - **No static architecture / import-boundary linter in CI**, allowing cycles and `PLC0415` deferred imports to grow silently.

---

## Prioritized Recommendations

Ordered by **impact-to-risk ratio**, mapped to `reduce-architecture-entropy` principles.

### Priority 1 — High-Impact Correctness & Graphability Wins

1. **Collapse Repulsive's ~45,550-node graph by 5–10×** *(Graphability · Deep Modules)*
   - **Problem:** `accept_shape_inplace` (24×7 = 168 launches/iter) and `grow_feasible_inplace` (16×3 = 48 launches/iter) unroll every trial in Python with zero early exit.
   - **Fix:**
     - **Short term (low risk, immediate ~3–5× speedup on CPU/CUDA graphs):** Guard `accept_shape_inplace` trials 1–23 and `grow_feasible_inplace` trials 1–15 with a single `any_set(pending)` + `ctx.bounded_loop` (or batched geometric-step trial windows: e.g., check after trials 1, 2, 4, 8, 16), so converged batches skip the remaining 20+ trials on device/CPU.
     - **Medium term (best graphability):** Fuse the per-env scalar/small-N trial steps (`_prepare_shape_trial_k` + `_reduce_trial_certificate_k` + `_decide_shape_k`) and evaluate candidate fractions in a single persistent block/tile kernel or parallel `[E, K_trials]` speculative batch (e.g., 4 trials in parallel per launch → 6 rounds max instead of 24), bringing total graph nodes from ~45,500 down to **< 4,000**.

2. **Fix the two small correctness/SSOT leaks immediately** *(Correctness · Single Source of Truth)*
   - Change `_clearance_margin_k` (`track_gen/_src/warp_generate_repulsive.py:878`) from `wp.clamp` to the exact same NaN-preserving `wp.where` comparison clamp used in `_copy_sized_k` and `publish_barriers_k` (better yet: extract one shared `@wp.func clamp_size(s)` in `ops/`).
   - Either add `"repulsive_disc": 8, "repulsive_wall": 9` to `BUILTIN_FAIL_BITS` in `stages/channels.py` (or move Repulsive's finished-road clearance into a registered plugin-style `validity.repulsive_barriers` stage using `StageBuilder.fail_bit`, which also deletes the hardcoded bits 8–9 completely — see #5).
   - Replace `object.__setattr__` mutations on frozen configs in `generator_binding.py` with `dataclasses.replace`.

### Priority 2 — Delete Dead & Duplicate Systems (*Deletion over Accumulation*)

3. **Delete the dead PR9 parallel inflation pipeline & `_scratch_view`** *(~800 LOC deleted)*
   - Remove `_Scratch`, `InflateScratch`, `RelaxScratch`, `_inflate_warp_alloc`, `_inflate_warp` from `track_gen/_src/warp_pipeline.py:599–1323`, remove `_scratch_view` from `track_gen/pipeline/legacy.py:430–476`, and drop `self._scratch` from `TrackGenerator.__init__`.
   - Move any remaining parity helpers solely into `tests/_reference_generators/` (or retire PR9 parity tests once 0.3.0 goldens are authoritative).
   - Unify `Track` allocation into `Track.alloc(layout)` as the single source of truth.

4. **Quarantine or drop `rng_kernels.py` (1,642 LOC)** *(~1,600 LOC deleted or decoupled)*
   - Verify whether any downstream Racing caller uses `PerEnvSeededRNG.sample_*_warp()` (given 0.3.0 already breaks legacy APIs).
   - If unused downstream: reduce `PerEnvSeededRNG` to a tiny ~80-LOC seed-array wrapper (or alias over `SeedState`) and delete `rng_kernels.py`.
   - If still needed: move it to an explicit `track_gen.rng` utility module and collapse the 6× duplicated 1D/2D/3D kernels using Warp generic/flat-index kernels (~300 LOC instead of 1,642).
   - Move `track_gen/_experimental/` out of `track_gen/` into a top-level `experiments/` directory so `pyproject.toml` no longer needs exclusion hacks.

### Priority 3 — Eliminate Layer Inversion & Cycles (*High Cohesion, Low Coupling*)

5. **Replace the 6-file Repulsive backdoor with 2 clean `Stage` primitives** *(Locality of Change)*
   - Support `@wp.struct` channel dtypes generically in `StageBuilder` (removing `from .._src.repulsive_clearance import RepulsiveBarriers` from `plugin/stage.py` and `stages/channels.py`).
   - Let a generator `Stage` declare an optional companion `post_validity` stage (e.g., `validity.repulsive_barriers` using standard `StageBuilder.fail_bit`) and a clean read-only `plan_hints` hook on `StageBuilder` (removing `_check_repulsive_clearance` special cases from `planner.py`, `generator_binding.py`, and `stages/track.py`).

6. **Split `_src/` into a strict acyclic DAG & add a CI import-boundary gate** *(Enforceable Architecture)*
   - Break `_src/` into:
     - `track_gen/_types/` (Layer 0: `Layout`, `Track`, `GateSequence`, `TrackGenConfig`, `GateGenConfig`, `runtime`)
     - `track_gen/_kernels/` (Layer 2: pure Warp kernels + built-in generators + utilities — zero imports from `pipeline`, `tools`, `course`, or `track_generator`)
     - Move `track_generator.py`, `gate_generator.py`, `generator_binding.py`, and `course.py` **up** to top-level facade modules (`track_gen/course.py`, `track_gen/generators.py`).
   - Split `pipeline/planner.py` (2,091 LOC) into focused modules (`validate.py`, `allocate.py`, `compile.py`) and merge `pipeline/legacy.py`'s non-dead config-to-spec builders into `pipeline/presets.py`.
   - Eliminate the `exec ↔ ops` cycle by moving the 20-line fill kernel into `exec/` (or having `ops.fill` re-export it).
   - **Lock it in with CI:** add a 40-line AST unit test in `tests/test_architecture_dag.py` enforcing (a) **0 subpackage cycles**, (b) **0 module-level SCCs**, (c) strict allowed import matrix (`L0 ← L1 ← L2 ← L3 ← L4 ← L5`), and (d) a ceiling/ban on `# noqa: PLC0415` deferred imports.

### Priority 4 — Medium-Term Simplification & Memory Optimization

7. **Unify scalar and variable-width kernels (`warp_width.py` + `warp_relax.py` + `warp_pipeline.py`)** *(Canonical Implementation)*
   - Once the 0.2.0.dev3 bit-exact regression gate is retired (0.3.0 already breaks Repulsive outputs), delete the 618-LOC `_w` kernel twin in `warp_width.py` and keep one canonical per-point width path (constant width simply fills `cl.half_width` once at build; overhead on GPU is negligible). Do the same for `warp_gate.py`'s duplicate frame/validity kernels.

8. **Make `stages/commit.py`'s 107 MB hold buffer lazy or opt-in, and support LRU/weakref in `GraphRunner`** *(Graphability · Memory)*
   - Allow `BatchSpec(maskable=False)` or lazy allocation on first `mask=` call outside capture (for `E=4096`, saves **107 MB VRAM per `TrackGenerator`** when masked regen is unused).
   - Add LRU eviction or `weakref.finalize` cleanup on `GraphRunner._graphs` keyed by `mask.ptr` so ephemeral masks don't permanently poison the 16-slot cache.
   - Deduplicate `_readback_max_checkpoints` / `_derive_max_props` into a shared perimeter helper, and strip historical `roadmap PR\d+` comments once 0.3.0 ships.

---

If you'd like, we can take any of these recommendations (e.g., **Priority 1: shrinking Repulsive's 45k-node graph**, **Priority 2: deleting dead PR9/RNG code**, or **Priority 3: breaking `_src/` into a verified acyclic DAG with a CI gate**) and design or implement it cleanly on an isolated worktree.

**Addressing Missing Imports**

I've identified a critical issue: `canvas/sdk/index.d.ts` is not present in the harness directory. This is preventing me from safely referencing `cursor/canvas` exports, a common source of runtime errors.

**Verifying Current State**

I'm thoroughly checking all numerical data, file paths, and line references against PR #4's HEAD commit (`b920c7f3`) to ensure absolute accuracy before finalizing the report. I'm also considering delivering the full architecture study directly in chat, complete with Mermaid diagrams and structured Markdown, to mitigate any potential issues.

**Analyzing Track Generation**

I'm delving into the track generation codebase, specifically noting the extensive size of `track_gen/` with 111 Python files and over 46,000 lines of code. The `_src` directory remains the core, accounting for nearly half of this.

**Detailing Package Dependencies**

I'm analyzing the `ops` package, noting its 12 files and 2,948 LOC. My focus is on identifying the 9 bidirectional subpackage cycles and 3 module-level SCCs, particularly `_src`'s interconnectedness with `pipeline`, `tools`, `seeds`, `exec`, `plugin`, `stages`, and `results`.

**Investigating Dependencies**

I'm examining the interconnectedness of the `ops` package further, particularly focusing on the identified 9 bidirectional subpackage cycles and 3 module-level SCCs. The root cause of `_src`'s central gravity seems to be its mixture of low-level kernels with top-level facades, creating dependencies across layers.

**Uncovering Configuration Complexity**

I'm examining how `_check_repulsive_clearance` interacts with `_gen_slot` and monkey-patching in `generator_binding.py`, revealing four distinct configuration surfaces, each with significant complexity and overlap. This interwoven structure is a key area of focus.

**Refining Clearance Logic**

I'm meticulously analyzing the `_clearance_margin_k` function within `warp_generate_repulsive.py`. My current focus is on a potential NaN-clamp mismatch, which could lead to unexpected behavior in clearance calculations, especially concerning road strips and discs.

**Revising Clearance Logic**

I'm analyzing a potential NaN-clamp mismatch in `_clearance_margin_k`, where it absorbs NaN unlike other functions that preserve it. This divergence is impacting clearance calculations, particularly for road strips and discs. I'm also tracking a drift in `BUILTIN_FAIL_BITS` where downstream readers may miss important bits.

**Observing Code Duplication**

I'm noting that `warp_relax.py` and `warp_pipeline.py` are twins, with `warp_gate.py` duplicating crucial functions. This presents a significant risk of bug fixes being missed in one of the duplicated sections.

**Uncovering Internal Logic**

I'm exploring how `_compat.py` isolates internals, specifically examining the three-tier capture model and graph runner states. I've confirmed nested `wp.capture_if` works on CUDA and that lifetime anchoring prevents use-after-free bugs. However, I've identified a significant graphability bottleneck with repulsive nodes exploding.

**Generating Graph Nodes**

I'm analyzing the significant generation of CUDA graph nodes within `repulsive_parallel_proposals.py`, noting the lack of inner early exits leads to approximately 45,550 nodes in a single graph. This is causing substantial costs in graph capture and instantiation. I've also identified a graph cache exhaustion issue where ephemeral mask arrays permanently consume slots, degrading performance.

**Optimizing Environment Recomputation**

I'm analyzing how environment recomputations are leading to redundant track copying. Specifically, `Course` bypasses segmentation when its producer has any HOST stage, causing full eager execution and inflating the workload. I'm also noting the process-lifetime dict for `_TORCH_WRAPPERS` indefinitely retains wrappers, a point worth documenting.

**Finding Dead Code**

I've discovered extensive dead code, including a nearly defunct 1,939 LOC RNG kernel suite that's no longer used in production. Additionally, several "god modules" and duplicated boilerplate code across multiple files are inflating complexity and posing maintenance risks.

**Finding Lingering Issues**

I'm continuing to uncover "evolutionary scar tissue," like outdated comments and experimental code, alongside a significant lack of static import-boundary checks in CI. This absence of checks is allowing unchecked package cycles and deferred imports to accumulate, impacting overall code health.
