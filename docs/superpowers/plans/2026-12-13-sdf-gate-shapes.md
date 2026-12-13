# SDF Gate Shapes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Gate collision and gate-pass detection driven by extensible analytic SDF gate
shapes (`GateShape`, `SquareFrame`, `RoundFrame`), replacing `FrameChecker`.

**Architecture:** A `GateShape` carries two `@wp.func`s (3D solid `sdf`, 2D `opening`)
plus up to 4 packed float params. `GateSDFChecker` and a shaped `ProgressTracker` path
build one kernel per shape function through a cached factory (Warp dynamic kernels), so
parameter values never recompile. `tools.GateCollision` + `Course.gates` /
`CourseConfig(gate_shape=)` hand the same shape to collision and progress. The
shape-less progress path is the untouched 0.3 kernel.

**Tech Stack:** Python 3.12, NVIDIA Warp ≥ 1.18, numpy (test oracle), pytest, Sphinx.

**Spec:** `docs/superpowers/specs/2026-12-13-sdf-gate-shapes-design.md`

## Global Constraints

- Work in worktree `.claude/worktrees/v4`, branch `v4` (from `origin/main` = 0.3.0). Never push unvalidated GPU code.
- Warp floor 1.18.0; CI also runs Warp `latest`.
- Breaking changes allowed (0.4): no shims, no deprecation aliases; every removal goes in `CHANGELOG.md`.
- Gate-local frame: x = forward/depth, y = left, z = up; `hs` = `GateSequence.half_size` (= `0.5 * gate_width`).
- `GateShape.sdf(p: wp.vec3f, hs: float, prm: wp.vec4f) -> float`, < 0 inside the material; `GateShape.opening(y: float, z: float, hs: float, prm: wp.vec4f) -> float`, < 0 inside the opening; `params()` returns ≤ 4 floats.
- Defaults: `SquareFrame(border=0.3, depth=0.05)`, `RoundFrame(border=0.3, depth=0.05)`; standard gate = `gate_width=0.9` + `SquareFrame()` (1.5 m outer).
- Shape-less `ProgressTracker` / `tools.Progress` / track mode: byte-identical to 0.3 and the same launch trace (kernel `_progress_update_k`), so the `pr15_course.json` topology entry for non-frame variants is unchanged.
- Every hot call stays allocation-free, capture-safe, `stream=` / `ctx=` aware, and loads its kernel's module at construction or attach (never compiles inside a capture).
- Local gate before each commit: `pytest -m "not cuda and not slow and not benchmark" -q` on the touched test files; before the branch is done: the full CPU lane plus `sphinx-build -W -b html docs docs/_build/html`.

## Review Focus

1. **NaN or invalid gates inside the window** (padding past `count`, `valid == 0`, NaN position): expect `hit=0, depth=0, distance=_BIG, normal=0, gate=-1` and no NaN in any output. Test: `test_gate_sdf_sentinels` (Task 2).
2. **Agent exactly on the medial plane or SDF gradient ≈ 0** (centre of a frame member, so central differences cancel): expect a finite unit normal or the zero vector, never NaN. Test: `test_gate_sdf_normal_degenerate` (Task 2).
3. **Per-env `gate_width` randomized**, so `hs` differs per gate: expect the opening and collision to follow each gate's own `hs`. Test: `test_gate_sdf_per_gate_half_size` (Task 2) and `test_shaped_pass_per_gate_half_size` (Task 3).
4. **`window` larger than the gate count** (e.g. 3 gates, `window=4`): the index wrap revisits a gate, which is harmless; expect the min to be correct and `gate` to be in `[0, n)`. Test: `test_gate_sdf_window_wraps` (Task 2).
5. **A user shape with fewer than 4 params or an invalid param** (negative border): `params()` is zero-padded to `vec4f`; `validate()` raises `ValueError` at checker or tracker construction. Test: `test_shape_validate_and_padding` (Task 1).

---

### Task 1: SDF building blocks and gate shapes

**Files:**
- Modify: `track_gen/ops/funcs.py` (add funcs, extend `__all__`)
- Create: `track_gen/_src/gate_shapes.py`
- Create: `tests/_gate_shape_oracle.py` (numpy closed forms)
- Test: `tests/test_gate_shapes.py`

**Interfaces:**
- Produces (`track_gen.ops.funcs`): `sd_box(p: vec3f, half: vec3f) -> float`, `sd_box2(y: float, z: float, hy: float, hz: float) -> float`, `sd_circle(y: float, z: float, r: float) -> float`, `sd_extrude(d2: float, x: float, half_depth: float) -> float`, `op_union(a, b) -> float`, `op_subtract(a, b) -> float` (a minus b, `max(a, -b)`), `op_intersect(a, b) -> float`.
- Produces (`track_gen._src.gate_shapes`, re-exported from `track_gen.collision`): `class GateShape` with class attributes `sdf: wp.Function`, `opening: wp.Function`, methods `params() -> tuple[float, ...]`, `validate() -> None`, `packed() -> wp.vec4f` (zero-padded; raises `ValueError` for > 4 params); `@dataclass(frozen=True) SquareFrame(border: float = 0.3, depth: float = 0.05)`, `RoundFrame(border: float = 0.3, depth: float = 0.05)`, both with `params() == (border, depth)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_gate_shapes.py`. A tiny test kernel `_eval_k(shape.sdf)` built inline evaluates `sdf` / `opening` at an `[N]` vec3f point array. Tests:
  - `test_square_sdf_matches_oracle`: 4096 points uniform in `[-1.2, 1.2]³`, `hs=0.45`, `SquareFrame()`; `np.testing.assert_allclose(kernel, oracle.square_frame_sdf(p, 0.45, 0.3, 0.05), atol=1e-5)`.
  - `test_round_sdf_matches_oracle`: the same with `RoundFrame()` and `oracle.round_frame_sdf`.
  - `test_square_sdf_known_points`: `sdf((0,0,0)) == 0.45` (centre of the opening, distance to the inner edge), `sdf((0,0.6,0)) < 0` (inside the border), `sdf((0,0.75,0)) == 0` (outer edge, atol 1e-6), `sdf((0.025,0.6,0)) ≈ 0` (depth face).
  - `test_openings`: `SquareFrame.opening(0.44, 0.44, 0.45) < 0`; `RoundFrame.opening(0.44, 0.44, 0.45) > 0` (a corner of the square, outside the disc); `RoundFrame.opening(0.3, 0.0, 0.45) < 0`.
  - `test_shape_validate_and_padding`: `SquareFrame(border=-0.1).validate()` raises `ValueError`; so do `depth=0` and a 5-param subclass's `packed()`; a 1-param subclass packs to `(v, 0, 0, 0)`.
  - `test_ops_funcs_exported`: every new name is in `track_gen.ops.funcs.__all__`.

- [ ] **Step 2: Run and confirm failure.** Run: `pytest tests/test_gate_shapes.py -q`. Expected: ImportError on `gate_shapes`.

- [ ] **Step 3: Implement the funcs and shapes.** `sd_extrude` is the standard extrusion `length(max((d2, |x|-h), 0)) + min(max(d2, |x|-h), 0)`. Square solid: `op_subtract(sd_box2(y,z,hs+b,hs+b), sd_box2(y,z,hs,hs))` extruded by `depth/2`; round solid: an annulus `|sd_circle(y,z,hs+b/2)| - b/2` extruded. Write the oracle with the same closed forms in numpy (not by calling the kernel). `validate()`: border > 0 and depth > 0.

- [ ] **Step 4: Run and confirm pass.** Run: `pytest tests/test_gate_shapes.py -q`. Expected: all pass.

- [ ] **Step 5: Commit** `feat(collision): SDF ops and GateShape / SquareFrame / RoundFrame`.

### Task 2: GateSDFChecker (+ frozen FrameChecker parity golden)

**Files:**
- Create: `track_gen/_src/collision_gate_sdf.py`
- Modify: `track_gen/collision.py` (export `GateShape`, `SquareFrame`, `RoundFrame`, `GateSDFChecker`, `GateContact`; update the module docstring)
- Create: `tests/tools/make_frame_parity_golden.py`, `tests/goldens/frame_parity_0.3.npz`
- Test: `tests/test_collision_gate_sdf.py`

**Interfaces:**
- Consumes: Task 1 `GateShape.sdf`, `.packed()`, `.validate()`.
- Produces: `@dataclass GateContact(hit: [E] int32, depth: [E] float32, distance: [E] float32, normal: [E] vec3f, gate: [E] int32)` with `clone()`; `class GateSDFChecker(seq: HasGateFrames, num_envs: int, shape: GateShape, radius: float, window: int = 4)` with `topology = "closed"`, `.result`, `.shape`, `bind_inputs(position)`, `bind_window(next_cp)`, `query(stream=None, *, ctx=None) -> GateContact`, and a module function `_gate_sdf_kernel(sdf: wp.Function) -> wp.Kernel` (cached in a module dict keyed by the `wp.Function` object; kernels made with `module="unique"`).

- [ ] **Step 1: Freeze the 0.3 parity golden first** (FrameChecker still exists). `tests/tools/make_frame_parity_golden.py`: a CPU `GateGenerator` (E=16, `gate_width=0.9`, seed 11, `z_profile="random_walk"`), 64 positions per env sampled within ±1.2 m of the target gate in its local frame, `FrameChecker(seq, E, radius=0.05, frame_thickness=0.3, frame_depth=0.05)` swept over `next_cp` values; save gate arrays, positions, `next_cp` and `hit` to `tests/goldens/frame_parity_0.3.npz`. Run: `python -m tests.tools.make_frame_parity_golden`. Expected: file written, and at least 10% of the hits are 1 (assert this in the script).

- [ ] **Step 2: Write the failing tests** in `tests/test_collision_gate_sdf.py`:
  - `test_parity_with_frozen_frame_checker`: load the npz, run `GateSDFChecker(SquareFrame(0.3, 0.05), radius=0.05)` on the same inputs; `hit` arrays are equal exactly.
  - `test_depth_distance_match_oracle`: random sequences; `distance == min_window(oracle.square_frame_sdf(local p) - r)` (atol 1e-5); `depth == max(0, -distance)`; `hit == (distance < 0)`; `gate == argmin`.
  - `test_normal_matches_oracle_gradient`: at points ≥ 1 cm from the medial surfaces, `normal` is unit (atol 1e-4) and within 1e-2 of the world-rotated analytic gradient; pushing `p + 1e-3·normal` increases `distance`.
  - `test_gate_sdf_sentinels`, `test_gate_sdf_normal_degenerate`, `test_gate_sdf_per_gate_half_size`, `test_gate_sdf_window_wraps`: as in Review Focus 1–4.
  - `test_custom_shape_and_kernel_cache`: a test-file `TallFrame(GateShape)` (a rectangular opening `hs × 2hs`, written with `ops.funcs`) gives the expected hit at `(0, 0, 1.5·hs)` (inside the tall opening, which would be solid for a square frame). Two `SquareFrame` checkers with different borders share `_gate_sdf_kernel(SquareFrame.sdf)` (same object); `TallFrame` gets a different kernel.
  - `test_validation_errors`: `radius <= 0`, `window < 1`, an E mismatch and an invalid shape all raise `ValueError` with the checker name in the message, mirroring today's `FrameChecker` messages.

- [ ] **Step 3: Run and confirm failure.** Run: `pytest tests/test_collision_gate_sdf.py -q`. Expected: ImportError.

- [ ] **Step 4: Implement** `GateSDFChecker`, mirroring `collision_frames.py`'s lifecycle (`_check_and_bind`, `_note_rebind`, `_probe_recorded`, `_call_context`, `ctx.launch`/`ctx.sync`). Window indexing is the same as `_frame_query_k`. Normal: central differences of `sdf` at the arg-min gate in local space, step `h = 1e-3 * (hs + 1e-3)` *(builder may tune)*, normalized with a zero-length guard, then `quat_rotate` to world. The sentinel distance is `_BIG` from `runtime`. Load the kernel's module in `__init__` (`wp.load_module(kernel.module, device)`).

- [ ] **Step 5: Run and confirm pass.** Run: `pytest tests/test_collision_gate_sdf.py tests/test_gate_shapes.py -q`. Expected: all pass.

- [ ] **Step 6: Commit** `feat(collision): GateSDFChecker with SDF gate shapes`.

### Task 3: Shape-aware pass detection

**Files:**
- Modify: `track_gen/_src/progress.py` (`ProgressTracker.__init__`, `update`), `track_gen/_src/collision_geom.py` (next to `_plane_pass`)
- Test: `tests/test_progress_shaped.py`

**Interfaces:**
- Consumes: Task 1 `GateShape.opening`, `.packed()`, `.validate()`.
- Produces: `ProgressTracker(checkpoints, position=None, *, shape: GateShape | None = None)`; `.shape` property; module function `_shaped_progress_kernel(opening: wp.Function) -> wp.Kernel` (cached, as in Task 2). With `shape=None`, `update()` launches the existing `_progress_update_k` with unchanged arguments.

- [ ] **Step 1: Write the failing tests** in `tests/test_progress_shaped.py`:
  - `test_round_corner_is_not_a_pass`: a one-gate-ahead setup from `CheckpointSet.from_gates` (CPU, `gate_width=0.9`); a straight segment through the target plane at local `(y, z) = (0.40, 0.40)`. `RoundFrame` gives `passed == 0` and `wrong_checkpoint == -1`; shape-less and `SquareFrame` give `passed == 1`.
  - `test_round_inside_disc_is_a_pass`: crossing at `(0.30, 0.0)` gives `passed == 1` for `RoundFrame`.
  - `test_wrong_way_follows_opening`: a backward crossing at the round-corner point gives `wrong_way == 0` for `RoundFrame` and `1` for the shape-less tracker.
  - `test_square_shape_equals_shapeless`: 200 random trajectories (CPU); every `ProgressEvents` field is equal exactly between `shape=SquareFrame()` and `shape=None`.
  - `test_shaped_pass_per_gate_half_size`: Review Focus 3.
  - `test_shapeless_kernel_unchanged`: `shape=None` launches `_progress_update_k`. Use the existing launch-trace helper from `track_gen.testing.trace`.

- [ ] **Step 2: Run and confirm failure.** Run: `pytest tests/test_progress_shaped.py -q`. Expected: TypeError on `shape=`.

- [ ] **Step 3: Implement.** Add `_plane_pass_shaped` as a factory-local `@wp.func` (closure over `opening`). It is the same as `_plane_pass` up to `u, v`, then accepts when `opening(-u, v, 0.5 * u_len, prm) <= 0.0`. The shaped kernel is the existing update kernel body with `_plane_pass` swapped for it and `prm: wp.vec4f` added. Don't duplicate the ~130-line body: refactor the body into a kernel factory parameterized by the pass function. The 0.3 kernel must stay a module-level kernel named `_progress_update_k`, with the same arguments, so the pr15 launch-trace goldens don't move. Verify with Step 4's golden run.

- [ ] **Step 4: Run and confirm pass, plus no 0.3 drift.** Run: `pytest tests/test_progress_shaped.py tests/test_course_composition.py tests/test_components.py -q -k "not frame"`. Expected: all pass, including the pr15 golden tests on darwin-arm64.

- [ ] **Step 5: Commit** `feat(progress): shape-aware gate pass detection`.

### Task 4: Course and tools integration

**Files:**
- Modify: `track_gen/tools/_adapters.py` (add `GateCollision`; `Progress(shape=)`), `track_gen/tools/__init__.py`, `track_gen/_src/course.py` (`CourseConfig`, `Course.gates`, `_components_for`, `_needs_boxes`, `StepResult` typing), `track_gen/testing/components.py:1414` (conformance case)
- Test: `tests/test_course_gate_shapes.py`

**Interfaces:**
- Consumes: Task 2 `GateSDFChecker`, `GateContact`; Task 3 `ProgressTracker(shape=)`.
- Produces: `tools.GateCollision(shape: GateShape, radius: float, *, window: int = 4, progress: str = "progress", name: str = "collision")` with `.shape`; `tools.Progress(*, source=None, name="progress", shape: GateShape | None = None)`; `CourseConfig.gate_shape: GateShape | None = None` (gates only; requires `agent_radius > 0`; exclusive with `post_radius > 0`); `Course.gates(..., collision=tools.GateCollision(...))` builds `tools.Progress(shape=collision.shape)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_course_gate_shapes.py`:
  - `test_gates_preset_with_gate_collision`: `Course.gates(presets.gates(num_envs=4, device="cpu", gate_width=0.9), collision=tools.GateCollision(SquareFrame(), 0.05), seeds=3)`; a step returns `type(res.contacts) is GateContact`; `course.components["progress"].utility.shape` is the same shape object.
  - `test_config_gate_shape_equals_preset`: `CourseConfig(mode="gates", gen=..., seeds=3, gate_shape=SquareFrame(), agent_radius=0.05)` gives byte-identical contacts and events to the preset over 20 steps of the same trajectory.
  - `test_config_validation`: `gate_shape` in track mode; `gate_shape` without `agent_radius`; `gate_shape` with `post_radius > 0`; `agent_radius` without `gate_shape`. Each raises `ValueError` naming the field.
  - `test_round_course_corner_crossing`: in a `RoundFrame` course, a scripted corner fly-through gives `passed == 0` and `hit == 1`.
  - Conformance: replace the `frame_collision` case in `track_gen/testing/components.py` with `"gate_collision": (lambda cc: tools.GateCollision(SquareFrame(), 0.05), ...)`.

- [ ] **Step 2: Run and confirm failure.** Run: `pytest tests/test_course_gate_shapes.py -q`. Expected: AttributeError on `tools.GateCollision`.

- [ ] **Step 3: Implement.** `GateCollision.attach`: the same as today's `FrameCollision.attach`, but it builds `GateSDFChecker` and loads the checker's kernel module instead of `collision_frames`. `Progress.attach` passes `shape` and loads the shaped kernel's module when a shape is set. `_needs_boxes`: `gate_shape` binds a sphere (position only), the same as frames today. `_components_for`: `gate_shape` → `Progress(shape=...)` + `GateCollision(...)`.

- [ ] **Step 4: Run and confirm pass.** Run: `pytest tests/test_course_gate_shapes.py tests/test_course_config.py -q` and `python -m track_gen.testing.conformance` (or the conformance pytest entry the repo uses). Expected: all pass.

- [ ] **Step 5: Commit** `feat(course): GateCollision component and gate_shape config`.

### Task 5: Remove FrameChecker and migrate tests and goldens

**Files:**
- Delete: `track_gen/_src/collision_frames.py`, `tests/test_collision_frames.py`
- Modify: `track_gen/_src/course.py` (drop `frame_collision`, `frame_thickness`, `frame_depth`, imports, docstrings, error texts), `track_gen/tools/_adapters.py` + `__init__.py` (drop `FrameCollision`), `track_gen/_src/progress.py:285` (docstring), and the tests `test_components.py`, `test_components_cuda.py`, `test_course_composition.py`, `test_course_gates_3d.py`, `test_no_host_sync.py`, `test_results.py`, `test_caller_capture_{cpu,cuda}.py`, `test_inplace_regen_{cpu,cuda}.py`, `test_generate_concurrent_cuda.py`, `tests/tools/make_pr14_goldens.py`, `tests/tools/make_pr15_course_goldens.py`
- Regenerate: `tests/goldens/pr14_utilities.json`, `tests/goldens/pr15_course.json` (darwin-arm64 key + topology)

**Interfaces:**
- Consumes: Tasks 2–4. Migration rule: `FrameChecker(seq, E, r, t, d)` → `GateSDFChecker(seq, E, SquareFrame(t, d), r)`; `FrameCollision(r, t, d)` → `GateCollision(SquareFrame(t, d), r)`; `frame_collision=True, frame_thickness=t, frame_depth=d` → `gate_shape=SquareFrame(t, d)`. Golden case names: `gates/frames.*` → `gates/gate_sdf.*` (hit, depth, distance, normal, gate); `course[gates,frames]` / `gates[frames]` → `course[gates,gate_sdf]` / `gates[gate_sdf]`; `test_no_host_sync` keys likewise.

- [ ] **Step 1: Delete and migrate.** Apply the migration rule everywhere `git grep -nE "FrameChecker|FrameContact|FrameCollision|frame_collision|frame_thickness|frame_depth|collision_frames" -- track_gen tests viz` finds a hit. Expected after: that grep prints nothing.

- [ ] **Step 2: Regenerate the darwin goldens.** First delete the `"topology"` key from `tests/goldens/pr15_course.json`, because `make_pr15_course_goldens.main()` only writes the topology when it is absent and would otherwise keep the stale frame launches. Then run `python -m tests.tools.make_pr14_goldens` and `python -m tests.tools.make_pr15_course_goldens`, then `git diff --stat tests/goldens`. Expected: only frame/gate_sdf entries and the gates-frames topology change. Every other hash and the shape-less topology are untouched; inspect the JSON diff to confirm.

- [ ] **Step 3: Run the CPU lane.** Run: `pytest -m "not cuda and not slow and not benchmark" -q`. Expected: all pass. The linux keys for the renamed cases are stale but aren't exercised on darwin.

- [ ] **Step 4: Commit** `refactor!: remove FrameChecker in favour of SDF gate shapes`.

### Task 6: Docs, figure, CHANGELOG

**Files:**
- Modify: `docs/gates-3d.rst` ("Frame collision" → "Gate collision (SDF shapes)"), `docs/utilities/collision.rst`, `docs/utilities/course.rst`, `docs/utilities/composing-a-course.rst`, `docs/utilities/overview.rst`, `docs/tutorials/gate-sequences.rst`, `docs/user-guide/rl-auto-reset.rst`, `docs/reference/result-contracts.rst`, `docs/reference/runtime.rst`, `docs/reference/api.rst` (new classes, `ops.funcs` SDF helpers), `docs/contributing/writing-a-component.rst`, `docs/_tools/nitpick_allowlist.txt`, `viz/render_collision_guide.py` (shapes + normals figure), `CHANGELOG.md` (`## 0.4.0 (unreleased)`, with Added / Removed / Migration entries per the Task 5 rule)
- Leave alone: `docs/library-readiness/**`, `docs/superpowers/**`, media manifests (history).

- [ ] **Step 1: Write the docs.** `gates-3d.rst` gets: the standard-gate snippet (`gate_width=0.9`, `tools.GateCollision(SquareFrame(), radius)`); a `RoundFrame` note on shape-aware passes; a custom `TallFrame` shape (the same code as the Task 2 test shape); the `GateContact` fields; and the note that `hits` match the old frame checker while `depth` can differ in the corners. Snippets must run under the repo's doc-snippet runner.

- [ ] **Step 2: Render the figure.** Run: `python viz/render_collision_guide.py` (gate-shape figure in light and dark). Expected: new PNGs referenced from `gates-3d.rst`.

- [ ] **Step 3: Build the docs.** Run: `sphinx-build -W -b html docs docs/_build/html` and `pytest tests/test_docs_links.py tests/test_docs_tools.py -q`. Expected: no warnings; tests pass.

- [ ] **Step 4: Commit** `docs: SDF gate shapes, shape-aware passes, 0.4 changelog`.

### Task 7: Cross-platform validation and goldens

**Files:**
- Regenerate: the `linux-aarch64-warp1.18.0` and `linux-x86_64-warp1.18.0` keys in `tests/goldens/pr14_utilities.json` and `pr15_course.json`

All three fragments must come from **identical source**. `capture_03_goldens merge` checks a digest of `track_gen/**.py` plus the non-test `tests/**.py`, and it rewrites each golden file with **only** the platforms it is given. So finish every code change first, capture darwin, aarch64 and x86_64 from that one commit, and merge all three together.

- [ ] **Step 0: Capture darwin.** Run: `python -m tests.tools.capture_03_goldens capture darwin.json` on the final commit.

- [ ] **Step 1: Run on spark-home (aarch64, GB10).** Sync the branch to `~/code/TrackGen-test/v4/`, then run `python -m tests.tools.capture_03_goldens capture spark.json` and copy the file back. Run the CUDA lane `pytest -m cuda -q` and the full suite `pytest -q`. Expected: all pass. Byte-snapshot drift is limited to the gate-sdf cases compared with the `v0.3.0` baseline on spark-home.

- [ ] **Step 2: Capture x86_64 on CI** (needs the user's go to push `v4` and dispatch). Trigger `tests.yml` via `workflow_dispatch` with `capture_goldens=true`, then download the `golden-1.18.0` artifact. Expected: a fragment with the same source digest.

- [ ] **Step 3: Merge the fragments.** Run: `python -m tests.tools.capture_03_goldens merge darwin.json spark.json golden-1.18.0.json`. Expected: the merge accepts all three (same source digest); the CPU lane passes locally.

- [ ] **Step 4: Commit** `test: regenerate 0.4 goldens for linux-aarch64 and linux-x86_64`. If CI capture is impossible, follow the spec's fallback: drop the `linux-x86_64` key and record it in the CHANGELOG.
