"""Course state and launch fingerprints for the 0.3 RNG baseline.

Use tests.tools.capture_03_goldens to capture and merge platform fragments together.
The historical filename identifies its coverage family; values use the current keying.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import warp as wp

GOLDEN = Path(__file__).resolve().parents[1] / "goldens" / "pr15_course.json"
#: The platform-independent entry: the launch digests of every case.
TOPOLOGY = "topology"
#: The digests of a case that ``TOPOLOGY`` keeps.
TOPOLOGY_KEYS = ("construct", "calls", "max_checkpoints")

DEV = "cpu"
E = 6
STEPS = 40

#: name -> (mode, kwargs): the PR14 E8 variants plus the defaulted
#: capacities (the plan bound, 70 at spacing 0.5; the elevated readback).
CASES = {
    "track[segments]": ("track", dict(collision="segments", checkpoint_spacing=0.5,
                                      max_checkpoints=64)),
    "track[sdf+heightfield]": ("track", dict(collision="sdf", sdf_resolution=16,
                                             heightfield_resolution=16,
                                             checkpoint_spacing=0.5, max_checkpoints=64)),
    "track[segments,2 boxes]": ("track", dict(collision="segments", max_boxes=2,
                                              checkpoint_spacing=0.4, max_checkpoints=80)),
    "track[no collision]": ("track", dict(collision=None, checkpoint_spacing=0.5,
                                          max_checkpoints=64)),
    "track[plan bound]": ("track", dict(collision="segments", checkpoint_spacing=0.5)),
    "track[elevated readback]": ("track-elev", dict(collision="segments",
                                                    checkpoint_spacing=0.5)),
    "gates[posts]": ("gates", dict(post_radius=0.03, localize_window=3)),
    "gates[posts,2 boxes]": ("gates", dict(post_radius=0.03, max_boxes=2)),
    "gates[frames]": ("gates", dict(frame_collision=True, agent_radius=0.05,
                                    frame_thickness=0.02, frame_depth=0.02)),
    "gates[none]": ("gates", dict()),
}


def platform_key() -> str:
    return f"{sys.platform}-{platform.machine()}-warp{wp.__version__}"


def _sha(obj) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()[:16]


def _sha_bytes(items) -> str:
    h = hashlib.sha256()
    for k, v in items:
        h.update(k.encode())
        h.update(v)
    return h.hexdigest()[:16]


def _i32(a) -> "wp.array":
    return wp.array(np.asarray(a, np.int32), dtype=wp.int32, device=DEV)


def _gen_spec(mode: str):
    from track_gen import presets

    if mode == "track":
        return presets.track(num_envs=E, device=DEV, on_invalid="keep")
    if mode == "track-elev":
        return presets.track(num_envs=E, device=DEV, on_invalid="keep",
                             elevation=("uniform", {"z_min": 0.0, "z_max": 2.0}))
    return presets.gates(num_envs=E, device=DEV, gate_width=0.3, on_invalid="keep")


def _state(c) -> dict:
    """``name -> bytes`` of every state buffer of course ``c`` (0.x names only)."""
    from track_gen.testing.capture import result_arrays

    out = {}

    def add(prefix, obj):
        for k, v in result_arrays(obj).items():
            out[f"{prefix}.{k}"] = np.ascontiguousarray(v.numpy()).tobytes()

    add("result", c.result)
    add("checkpoints", c.checkpoints)
    out["epoch"] = c.seeds.epoch.numpy().tobytes()
    out["seeds"] = c.seeds.seeds.numpy().tobytes()
    sr = c._step_result
    if sr is not None:
        for part in ("events", "contacts", "frame"):
            obj = getattr(sr, part)
            if obj is not None:
                add(part, obj)
        out["valid"] = sr.valid.numpy().tobytes()
    if c._posts is not None:
        out["posts"] = c._posts.numpy().tobytes()
    if c.checkpoint_sampler is not None:
        out["sampler.truncated"] = c.checkpoint_sampler.truncated.numpy().tobytes()
    if c.heightfield is not None:
        add("heightfield", c.heightfield._hf)
    if c.course_line is not None:
        add("line", c.course_line.centerline)
    p = c.progress
    for k in ("_prev_pos", "_next", "_laps", "_progress", "_seen"):
        out[f"progress.{k}"] = getattr(p, k).numpy().tobytes()
    if c.localizer is not None:
        out["localizer._last"] = c.localizer._last.numpy().tobytes()
        out["localizer._seen"] = c.localizer._seen.numpy().tobytes()
    return out


def _roles(c, extra=()):
    """Every buffer a launch of ``c`` may touch, labelled by role."""
    from track_gen.testing.trace import buffers_of

    objs = [c.generator, c.rng, c._regen_mask, c._regen_flag, c._reset_all_mask,
            c._reseed_buf] + list(c._components) + list(extra)
    names = ["gen", "rng", "regen_mask", "regen_flag", "reset_all", "reseed"] + \
        [f"comp{i}" for i in range(len(c._components))] + \
        [f"x{i}" for i in range(len(extra))]
    return buffers_of(*objs, root=names)


_LEGACY_KERNEL_MODULES = {
    "track_gen.ops.latch.": "track_gen._src.generator_binding.",
    "track_gen._kernels.": "track_gen._src.",
    "track_gen.checkpoints.": "track_gen._src.checkpoints.",
    "track_gen.collision.": "track_gen._src.collision.",
    "track_gen.heightfield.": "track_gen._src.heightfield.",
    "track_gen.localize.": "track_gen._src.localize.",
    "track_gen.progress.": "track_gen._src.progress.",
    "track_gen.props.": "track_gen._src.props.",
    "track_gen.course.": "track_gen._src.course.",
}


def _canonical_kernel(name):
    if isinstance(name, str):
        for cur, legacy in _LEGACY_KERNEL_MODULES.items():
            if name.startswith(cur):
                return legacy + name[len(cur):]
    return name


def _topology(trace, roles) -> "tuple[str, list]":
    """``"<launches>:<sha>"`` of a trace's topology, and the topology itself."""
    topo = [
        (rec[0], _canonical_kernel(rec[1]), *rec[2:])
        for rec in trace.topology(roles, scalars=True)
    ]
    return f"{len(topo)}:{_sha(topo)}", topo


def _bind(c, B: int):
    pos = wp.zeros(E, dtype=wp.vec3f, device=DEV)
    if c._needs_boxes():
        ori = wp.array(np.tile(np.float32([0, 0, 0, 1]), (E * B, 1)), dtype=wp.quatf,
                       device=DEV)
        he = wp.array(np.full((E * B, 2), 0.03, np.float32), dtype=wp.vec2f, device=DEV)
        bp = wp.zeros(E * B, dtype=wp.vec3f, device=DEV) if B > 1 else None
        c.bind(pos, ori, he, bp)
        return pos, bp, [pos, ori, he] + ([bp] if bp is not None else [])
    c.bind(position=pos)
    return pos, None, [pos]


def _positions(c, mode: str, s: int) -> np.ndarray:
    if mode != "gates":
        pts, cnt = c.result.center, c.result.count
    else:
        pts, cnt = c.course_line.centerline.center, c.course_line.centerline.count
    n = int(pts.shape[0]) // E
    p = pts.numpy().reshape(E, n, 3)
    k = cnt.numpy()
    out = np.zeros((E, 3), np.float32)
    for e in range(E):
        m = int(min(k[e], n))
        if m >= 3:
            out[e] = p[e, (s * 7 + 5 * e) % m] + np.float32([0.01 * ((s + e) % 3), 0.0, 0.0])
    return out


def _calls(s: int, seeds_arr) -> list:
    calls = [("step", lambda c: c.step())]
    if s == 9:
        calls.append(("regenerate(mask, advance)",
                      lambda c: c.regenerate(mask=c._g_m1, advance=True)))
    if s == 17:
        calls.append(("reset(mask)", lambda c: c.reset(c._g_m2)))
    if s == 23:
        calls.append(("regenerate()", lambda c: c.regenerate()))
    if s == 25:
        calls.append(("regenerate(advance)", lambda c: c.regenerate(advance=True)))
    if s == 29:
        calls.append(("generate(seeds=int)", lambda c: c.generate(seeds=77)))
    if s == 31:
        calls.append(("generate(seeds=array)", lambda c: c.generate(seeds=seeds_arr)))
    if s == 33:
        calls.append(("regenerate(inputs mask)", lambda c: c.regenerate(
            mask=c.inputs["regen_mask"], advance=True)))
    if s == 35:
        calls.append(("enqueue_generate(mask)", lambda c: c.enqueue_generate(
            mask=c._g_m1, advance=True)))
    return calls


def _build_course(mode: str, kw: dict):
    from track_gen import PerEnvSeededRNG, tools
    from track_gen.course import Course

    spec = _gen_spec(mode)
    rng = PerEnvSeededRNG(seeds=11, num_envs=E, device=DEV)
    if mode != "gates":
        col = kw.get("collision")
        if col is not None and ("sdf_resolution" in kw or "max_boxes" in kw):
            col = tools.BandCollision(
                col,
                sdf_resolution=kw.get("sdf_resolution", 256),
                max_boxes=kw.get("max_boxes", 1),
                size_hi=None,
            )
        extra = [tools.HeightFieldBake(kw["heightfield_resolution"], size_hi=None)] \
            if "heightfield_resolution" in kw else []
        return Course.track(
            spec,
            checkpoint_spacing=kw["checkpoint_spacing"],
            collision=col,
            max_checkpoints=kw.get("max_checkpoints"),
            extra=extra,
            seeds=rng,
        )
    if kw.get("frame_collision"):
        col = tools.FrameCollision(kw["agent_radius"], kw["frame_thickness"],
                                   kw["frame_depth"])
    elif "post_radius" in kw:
        col = tools.DiscCollision(kw["post_radius"], max_boxes=kw.get("max_boxes", 1)) \
            if "max_boxes" in kw else kw["post_radius"]
    else:
        col = None
    return Course.gates(
        spec,
        collision=col,
        localize_window=kw.get("localize_window"),
        seeds=rng,
    )


def run_case(name: str) -> "tuple[dict, dict]":
    """``(digests, topologies)`` of one case: ``digests`` = ``{"construct", "calls":
    {call: digest}, "state": [per-step digest], "final": {field: digest},
    "max_checkpoints"}``; ``topologies`` = ``call -> topology`` (diagnostics)."""
    from track_gen.testing import trace_launches

    mode, kw = CASES[name]
    with trace_launches() as tc:
        c = _build_course(mode, kw)
    B = int(kw.get("max_boxes", 1))
    pos, bp, bound = _bind(c, B)
    c._g_m1 = _i32([1, 0, 1, 0, 0, 1])
    c._g_m2 = _i32([0, 1, 1, 0, 1, 0])
    seeds_arr = _i32(np.arange(E) + 300)
    extra = bound + [c._g_m1, c._g_m2, seeds_arr]
    topos = {}
    d, topos["construct"] = _topology(tc, _roles(c, bound))
    out = {"construct": d, "calls": {}, "state": [],
           "max_checkpoints": getattr(c.checkpoint_sampler, "max_checkpoints", None)}
    for s in range(STEPS):
        x = _positions(c, mode, s)
        wp.copy(pos, wp.array(x, dtype=wp.vec3f, device=DEV))
        if bp is not None:
            wp.copy(bp, wp.array(np.repeat(x, B, axis=0), dtype=wp.vec3f, device=DEV))
        for label, fn in _calls(s, seeds_arr):
            with trace_launches() as t:
                fn(c)
            key = f"{s:02d} {label}"
            out["calls"][key], topos[key] = _topology(t, _roles(c, extra))
        st = _state(c)
        out["state"].append(_sha_bytes(sorted(st.items())))
    out["final"] = {k: _sha_bytes([(k, v)]) for k, v in sorted(_state(c).items())}
    return out, topos


def compute() -> dict:
    """``case -> digests`` on the current tree (CPU)."""
    wp.config.quiet = True
    wp.init()
    return {name: run_case(name)[0] for name in CASES}


def load() -> dict:
    return json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}


def topology_of(digests: dict) -> dict:
    """``case -> {construct, calls, max_checkpoints}`` of :func:`compute`'s output."""
    return {name: {k: d[k] for k in TOPOLOGY_KEYS} for name, d in digests.items()}


def main() -> None:
    data = load()
    data[platform_key()] = compute()
    topo = topology_of(data[platform_key()])
    if TOPOLOGY not in data:
        data[TOPOLOGY] = topo
    elif data[TOPOLOGY] != topo:
        print(f"note: the launches on {platform_key()} differ from the {TOPOLOGY!r} entry "
              f"in {sorted(k for k in topo if topo[k] != data[TOPOLOGY].get(k))}; this "
              f"platform's own entry is used here")
    GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(f"wrote {GOLDEN} [{platform_key()}]: {sorted(data[platform_key()])}")


if __name__ == "__main__":
    main()
