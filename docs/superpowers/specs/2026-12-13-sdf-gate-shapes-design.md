# SDF gate shapes — design

Status: draft for approval · Target: 0.4 (branch `v4`, cut from `origin/main` = 0.3.0) · Breaking changes allowed

## Intent

Drone-racing courses need gate collision that matches real gates. Today gates mode has
two options: gate posts as 2D discs (`DiscCollision`) and a hard-coded square frame
(`FrameCollision` / `FrameChecker`: four boxes, thickness + depth knobs). Real gates come
in different shapes. The standard racing gate is a thin square frame, **1.5 m outer with a
30 cm border** (so a 0.9 m opening). We want gate geometry described by **analytic 3D
signed distance functions (SDFs)**, from an **extensible** set: the library ships the
common shapes, and a user can add a new one without editing the library.

## Goals

- A gate-collision utility whose gate geometry is an analytic SDF in the gate's local frame.
- An extensible shape API: a shape is a small Python object carrying a Warp SDF function
  and a few float parameters. Library shapes and user shapes go through the same path.
- Built-in shapes: `SquareFrame` (the default racing gate) and `RoundFrame`.
- Richer contact than today: hit, penetration depth, signed clearance, contact normal,
  and which gate was nearest.
- The same runtime properties as `FrameChecker`: one kernel per query, allocation-free,
  CUDA-graph-capture safe, `LaunchContext`/stream aware, windowed around the current target.
- Replace `FrameChecker` / `FrameCollision` / the `frame_*` config fields. There is one
  gate-solid collision path, not two.
- **Shape-aware pass detection:** a gate pass counts only when the crossing point lies
  inside *that shape's* opening (a round gate's opening is round), so a pass and a frame
  hit cannot both come from the same point.

## Non-goals

- Mesh-baked or grid SDFs (decided against: analytic shapes only).
- Per-env or per-gate shapes in one batch. One shape (one set of shape parameters) per
  checker. The *opening size* still varies per gate (it follows `half_size`).
- Changing `DiscCollision` (post discs stay: they are the cheap 2D option).
- Changing the generator: `presets.gates` keeps `gate_width=0` as default, and the gate
  self-collision relaxation keeps spacing gates by `gate_width` (it does not know about the
  border). Docs show `gate_width=0.9` for the standard gate.
- Pass detection that accounts for the agent's radius (it stays a centre-point test).
- Non-sphere agents (oriented boxes vs SDF gates). The agent stays a sphere, as in `FrameChecker`.

## Anti-goals

- A shape that needs a library edit to add.
- A per-shape-value recompile: changing `border`/`depth` on a new checker must not
  rebuild the kernel; only a new SDF *function* compiles a new kernel.
- Losing graph-capture safety or adding per-query allocation.

## Decisions (made with the user)

1. **Extensible analytic shapes, approach B + C.** Shapes are user-writable objects;
   `FrameChecker` is removed rather than kept beside the new path.
2. **Default gate = 1.5 m outer, 0.3 m border.** The opening follows the generator's
   per-gate `half_size` (`0.5 * gate_width`, randomizable per env); the shape owns border
   and depth. 1.5 m outer therefore means `gate_width=0.9` with `SquareFrame(border=0.3)`.
3. **Pass detection follows the shape** (asked after the review; the user picked it over
   keeping the square pass test plus a docs note).
4. **Ships in 0.4, breaking.** No shims, no deprecation cycle; every break goes in the
   CHANGELOG / migration notes.

## Approaches considered

- **A. Built-in shape list, one kernel with a branch per shape ID.** Simplest; one kernel
  overall. Adding a shape means editing the library kernel. Rejected: it fails the
  "extensible without a library edit" goal.
- **B. Shape objects with a Warp SDF function; one cached kernel per SDF function.**
  User-writable shapes, about 10 lines each; one small JIT compile per new shape function.
  **Chosen.**
- **C. Replace `FrameChecker` with B's square frame.** One gate-solid path, no duplicate
  square code; breaking. **Chosen, together with B.**

## Design

### Shape API (`track_gen.collision`)

```python
class GateShape:
    """Base class. Subclasses set ``sdf`` and implement ``params()``."""
    sdf: wp.Function     # @wp.func (p: wp.vec3f, hs: float, prm: wp.vec4f) -> float
    opening: wp.Function # @wp.func (y: float, z: float, hs: float, prm: wp.vec4f) -> float
                         # signed 2D distance, < 0 inside the opening (pass detection)
    def params(self) -> tuple[float, ...]: ...   # up to 4 floats, packed into prm
    def validate(self) -> None: ...              # optional: raise ValueError on bad values
```

- `p` is the query point in the **gate-local frame** (x = forward/depth, y = left,
  z = up — the existing `orientation` convention). `hs` is that gate's `half_size`
  (opening half-extent). `prm` holds the shape's parameters. The function returns the
  signed distance to the gate *solid*: negative inside the material, positive outside.
  The opening is "outside".
- `params()` values are passed as a kernel argument, so new values never recompile.
  Four floats is the cap in v1. That's enough for the built-ins and simple custom shapes,
  and it keeps the kernel signature fixed. If a shape needs more, raise the cap to an
  `mat44`/struct later; that is out of scope now.
- Built-in shapes:
  - `SquareFrame(border=0.3, depth=0.05)`: exact SDF of a square annulus (outer half
    `hs + border`, inner half `hs`) extruded to `depth` along x.
  - `RoundFrame(border=0.3, depth=0.05)`: exact SDF of an annulus (inner radius `hs`,
    outer `hs + border`) in the y-z plane, extruded to `depth` along x.
  - The defaults reproduce the standard gate with `gate_width=0.9`. The 5 cm depth is
    *my call* (a "thin" gate); flag it if your sim asset differs.
- SDF building blocks, exported for user shapes as `@wp.func`s in `track_gen.ops.funcs`
  (same convention as the existing funcs): `sd_box`, `sd_box2`, `sd_circle`,
  `sd_extrude`, `op_union`, `op_subtract`, `op_intersect`. The built-in shapes are
  written with these, so the docs example of a user shape (a hexagonal or ladder gate)
  reads exactly like the library's own.

### Checker (`track_gen.collision.GateSDFChecker`)

Lives in a new `track_gen/_kernels/collision_gate_sdf.py` and replaces
`collision_frames.py`. It mirrors `FrameChecker`'s lifecycle and conventions:

- `GateSDFChecker(seq: HasGateFrames, num_envs, shape: GateShape, radius, window=4)`;
  `bind_inputs(position)`; `bind_window(next_cp)`; `query(stream=None, *, ctx=None)`;
  `.result`; `topology = "closed"`; uses `_check_and_bind`, `_note_rebind`,
  `_probe_recorded` and `_call_context` the way `FrameChecker` does.
- Kernel: built by a factory that closes over `shape.sdf` (Warp dynamic kernel creation)
  and cached per SDF function object (module-level dict). The checker loads the module at
  construction, so `query()` never compiles inside a capture.
- Per env: the same window as today (`prev, target, next window-2` gates, NaN/invalid
  skipped). For each gate it transforms the agent position into the gate frame
  (`quat_rotate_inv`) and evaluates `d = sdf(lp, hs, prm) - radius`. It keeps the minimum
  over the window.
- Result `GateContact` (preallocated, overwritten in place, `clone()`):
  - `hit [E] int32`: 1 iff the minimum `d < 0`.
  - `depth [E] float32`: `max(0, -min d)`, the same meaning as `FrameContact.depth`.
  - `distance [E] float32`: the minimum `d` (signed sphere-surface clearance; positive =
    clear). Useful for reward shaping. `+inf` (or `_BIG`) when no gate is checkable.
  - `normal [E] vec3f`: the world-frame unit gradient of the SDF at the nearest gate,
    pointing away from the material (the push-out direction). It's computed by central
    differences in the local frame and rotated to world. Zero vector when no gate is checkable.
  - `gate [E] int32`: index of the nearest gate, or -1.
- Invalid env, NaN position, or no checkable gate: `hit=0, depth=0`, the sentinels
  above. This matches how `FrameChecker` treats the same cases today.

### Shape-aware pass detection (`track_gen.progress`)

Today `_plane_pass` (`track_gen/_kernels/collision_geom.py`) finds where the agent's motion
segment crosses the target's plane, then accepts the crossing when `|u| <= u_half` and
`|v| <= v_half`. Here `u` is the lateral coordinate along left→right, `v` is the vertical,
and `v_half` = `CheckpointSet.up_half`. That's a rectangle, which is a square for gates.

- `GateShape` gains a second function, **`opening`**:
  `@wp.func (y: float, z: float, hs: float, prm: wp.vec4f) -> float`. It is a signed 2D
  distance in the gate plane, **negative inside the opening**. The coordinates are the
  gate-local `y` (left) and `z` (up), so the progress code passes `y = -u` and `z = v`.
  `hs` is the opening half-size and `prm` holds the same packed parameters as `sdf`.
  `SquareFrame.opening` is the square `max(|y|, |z|) - hs`; `RoundFrame.opening` is the
  disc `sqrt(y² + z²) - hs`. A custom shape writes both functions. Keeping them separate
  (rather than deriving the opening from `sdf`) avoids confusing "outside the frame" with
  "inside the opening"; both are positive in `sdf`.
- The opening test replaces the rectangle test when a shape is given:
  `opening(-u, v, hs, prm) <= 0`. Here `hs` is the checkpoint's half-width
  (`0.5 * |right - left|`), which equals the gate's `half_size`. This one test drives
  all three uses: forward passes, wrong-way crossings, and the wrong-checkpoint scan.
- `ProgressTracker(checkpoints, ..., shape: GateShape | None = None)` and
  `tools.Progress(..., shape=None)`. With `shape=None` (track mode, and gates without a
  shape) the existing kernel runs unchanged, so the 0.3 behavior is **byte-identical**
  and its goldens stay as they are. With a shape, the tracker uses a per-`opening`-function
  kernel, built and cached the same way as the collision kernel.
- Pass detection stays a **centre-point** test, as today: the agent's radius isn't
  subtracted from the opening. A drone that clips the frame while its centre is inside
  the opening scores both a pass and a hit, and that is correct.
- `Course.gates(..., collision=tools.GateCollision(shape, r))`: the preset hands the same
  `shape` to its `Progress` component, so collision and passes always agree. With the
  flat config, `CourseConfig(gate_shape=...)` does the same. Hand-composed courses pass
  `shape=` to both components themselves; a mismatch is the user's call and isn't checked.

### Course integration

- `tools.GateCollision(shape, radius, *, window=4, progress="progress", name="collision")`
  replaces `tools.FrameCollision`. Same `requires`, `after`, `inputs`, attach/bind/step
  pattern.
- `Course.gates(..., collision=...)` accepts `None`, a post radius, or a component (now
  `tools.GateCollision(...)`); unchanged otherwise.
- `CourseConfig`: remove `frame_collision`, `frame_thickness`, `frame_depth`; add
  `gate_shape: GateShape | None = None`. `gate_shape` requires `agent_radius > 0`, is
  gates-only, and is mutually exclusive with `post_radius > 0`. The error messages follow
  the existing ones.
- `StepResult.contacts` type union: `FrameContact` → `GateContact`.

### Removals (0.4 breaking list)

`FrameChecker`, `FrameContact`, `tools.FrameCollision`, `CourseConfig.frame_collision`,
`.frame_thickness`, `.frame_depth`, `track_gen/_kernels/collision_frames.py`,
`tests/test_collision_frames.py`. Migration line:
`FrameCollision(r, t, d)` → `GateCollision(SquareFrame(border=t, depth=d), r)`.
Note for the migration text: the old checker's depth came from the deepest of the four
member boxes; the new one is the exact frame SDF. Hits are identical; depth can differ
inside the corner overlap regions.

## Testing

- A CPU numpy oracle for `SquareFrame` and `RoundFrame` SDFs (exact closed forms) and for
  the windowed min/argmin. Kernel results are compared at points sampled inside the
  material, inside the opening, outside, at the corners, and along the depth faces.
- A parity test against the 0.3 `FrameChecker` before it is deleted: the same `hit` flags
  for `SquareFrame(t, d)` vs `FrameChecker(t, d)` on random sequences. Freeze the 0.3
  results as a small **value** golden (positions + expected hits, compared exactly, not a
  byte hash), so it is platform-independent and survives the old code's removal.
  *(My call.)*
- Existing byte-hash goldens (`tests/goldens/pr14_utilities.json`: `gates/frames.*`;
  `tests/goldens/pr15_course.json`: `course[gates,frames]`, `gates[frames]`, and their
  generator scripts in `tests/tools/`): replace the frame entries with gate-SDF
  entries (hit, depth, distance, normal, gate). Regenerate `darwin-arm64` locally and
  `linux-aarch64` on spark-home. `linux-x86_64` can't be regenerated locally (the x86_64
  workstation is dead), so that key is regenerated on CI (the `ubuntu-latest` CPU job, or
  the self-hosted x64 runner) through a one-off workflow run that uploads the generator
  output. The golden tests skip per *platform key*, not per case, so a stale x86_64 key
  would fail rather than skip. Regenerating it is a merge blocker. The fallback, if CI
  can't do it, is to drop the whole x86_64 key, which skips those golden tests on x86_64.
  *(My call.)*
- Pass detection: for `RoundFrame`, a crossing through the square's corner (inside the
  square, outside the disc) is not a pass, and a crossing inside the disc is. For
  `SquareFrame`, results equal the shape-less tracker on random trajectories (the same
  opening). Wrong-way and wrong-checkpoint follow the same opening. The track-mode and
  shape-less goldens are unchanged.
- A normal check: the finite-difference normal against the analytic gradient of the oracle.
- A custom shape defined in the test file, which proves extensibility and the kernel
  cache (two checkers with the same function share one kernel; a new function compiles one more).
- Contract/conformance through the existing `track_gen.testing` component harness;
  CUDA-graph capture test (as `test_collision_cuda_graph.py`); `Course` config validation
  tests updated for the new or removed fields.
- Per the repo workflow: CPU lane + `sphinx -W` locally, then the GPU run on spark-home
  (CUDA lane + full suite) before pushing.

## Docs

- `docs/gates-3d.rst` "Frame collision" → "Gate collision (SDF shapes)", with the
  standard-gate example (`gate_width=0.9`, `SquareFrame()`), a custom-shape example, and
  a figure from `viz/render_collision_guide.py` showing the shapes and contact normals.
- `docs/utilities/collision.rst` and `composing-a-course.rst`: replace the
  `FrameCollision` mentions; CHANGELOG/migration entry for 0.4.

## Left to the builder

- The finite-difference step for normals (relative to `hs`/border is fine).
- Exact module/kernel caching mechanics within Warp ≥ 1.18 (e.g. `module="unique"`).
- Whether the `ops.funcs` SDF helpers get their own submodule section in the API reference.
- The benchmark addition (`benchmark_collision.py` gate case), if cheap.
