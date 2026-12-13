"""Compare centerline generators on quality / diversity / speed (dev tool — NOT runtime).

Runs each registered generator over a fixed seed suite through the full pipeline, reads the
pre-relax centerline (``gen.program.tap("cl.xy", after="resample")``) and post-relax Track
in ONE pass, and computes metrics host-side in numpy. Characterizes; never gates.

    .venv/bin/python -m benchmarks.compare_generators            # all generators, cpu, E=4096
    .venv/bin/python -m benchmarks.compare_generators --cuda --E 8192
    .venv/bin/python -m benchmarks.compare_generators --generators polar \\
        --generator-params '{"polar": {"polar_num_knots": 9}}'

Each generator gets its OWN ``generator_params`` (``None``: its default Params), so a
plugin generator with Params runs from a plain ``PipelineSpec`` and one generator's
Params are never carried over to another.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from typing import Any, Mapping

import numpy as np
import warp as wp

from track_gen import PerEnvSeededRNG, TrackGenerator, presets
from track_gen.pipeline import PipelineSpec, StageRef
from track_gen.plugin import registry
from benchmarks import track_metrics as tm

_COMPACTNESS_DEGENERATE_THRESHOLD = 0.90
_COMPACTNESS_DEGENERATE_RATE_MAX = 0.25


def _real_points(flat_xy: np.ndarray, e: int, n_max: int, count: int) -> np.ndarray:
    """Slice env e's first `count` real points from a flat [E*n_max, 2] numpy array."""
    base = e * n_max
    return flat_xy[base:base + count]


def _spec_for_generator(base_spec: PipelineSpec, name: str, E: int,
                        generator_params=None) -> PipelineSpec:
    """Return ``base_spec`` adapted for generator ``name`` over ``E`` envs."""
    gen_idx = base_spec._generator_index()
    gen_ref = base_spec.stages[gen_idx]
    new_gen = StageRef("generator", name, params=generator_params,
                       id=gen_ref.id, ports=gen_ref.ports, capacity=gen_ref.capacity)
    provides = presets._provides(registry, "generator", name, generator_params)
    stages = []
    for ref in base_spec.replace(gen_ref.slot_id, new_gen).stages:
        if ref.kind == "post_validity":
            continue
        if "half_width" in provides and ref.kind == "width":
            continue
        if "z" in provides:
            if ref.kind == "elevation":
                continue
            if (ref.kind, ref.name) == ("lift", "flat"):
                ref = StageRef("lift", "elevated", id=ref.id, ports=ref.ports)
        stages.append(ref)
    existing = {(r.kind, r.name) for r in stages}
    post_validity = [
        StageRef(k, n) for k, n in presets._required_post_validity(registry, name)
        if (k, n) not in existing
    ]
    if post_validity:
        last_val = max((i for i, r in enumerate(stages) if r.kind == "validity"),
                       default=len(stages) - 1)
        stages[last_val + 1:last_val + 1] = post_validity
    return dataclasses.replace(
        base_spec,
        batch=dataclasses.replace(base_spec.batch, num_envs=E),
        stages=tuple(stages),
    )


def run_generator(name, seed_base, E, base_spec, generator_params=None) -> dict:
    """Metrics of generator ``name`` over ``E`` envs seeded from ``seed_base``.

    The spec is ``base_spec`` with ``generator=name``, ``num_envs=E`` and
    ``generator_params=generator_params`` (a Params instance, a mapping of its fields,
    or ``None`` for the generator's defaults): ``base_spec``'s own
    ``generator_params`` are always replaced, never carried over to ``name``.
    """
    spec = _spec_for_generator(base_spec, name, E, generator_params)
    n_max = int(spec.batch.n_max)
    device = str(spec.batch.device)
    rng = PerEnvSeededRNG(seeds=int(seed_base), num_envs=E, device=device)
    gen = TrackGenerator(spec, rng)

    track = gen.generate(E)
    if "cuda" in device:
        wp.synchronize()

    # Read back once. The cl.xy version right after the constant-spacing resample is the
    # pre-relax centerline (the relax stage writes a new version, so it survives the run).
    # Track.center is post-relax.
    pre = wp.to_torch(gen.program.tap("cl.xy", after="resample")).cpu().numpy()
    # Track.center is vec3f (z = 0); the metrics are planar — project to xy.
    post = wp.to_torch(track.center).cpu().numpy()[:, :2]
    valid = wp.to_torch(track.valid).cpu().numpy().astype(bool)
    count = wp.to_torch(track.count).cpu().numpy().astype(int)

    lengths, compactness, peak_k, lap_times, chicanes, straights = [], [], [], [], [], []
    compactness_degenerate = 0
    pre_self_int = 0
    disp_sum, disp_pts = 0.0, 0
    for e in range(E):
        c = int(count[e])
        if c < 4:
            continue
        post_e = _real_points(post, e, n_max, c)
        pre_e = _real_points(pre, e, n_max, c)
        if not np.isfinite(post_e).all():
            continue
        if np.isfinite(pre_e).all() and tm.self_intersects(pre_e):
            pre_self_int += 1
        if valid[e]:
            lengths.append(tm.perimeter(post_e))
            cpt = tm.compactness(post_e)
            compactness.append(cpt)
            if cpt > _COMPACTNESS_DEGENERATE_THRESHOLD:
                compactness_degenerate += 1
            rl = tm.racing_line_proxy(post_e)
            peak_k.append(rl["peak_curvature"])
            lap_times.append(rl["lap_time"])
            chicanes.append(tm.chicane_count(post_e))
            straights.append(tm.straight_fraction(post_e))
        if np.isfinite(pre_e).all():
            disp_sum += float(np.linalg.norm(post_e - pre_e, axis=1).sum())
            disp_pts += c

    # Warm timing of generate() alone.
    for _ in range(2):
        gen.generate(E)
    if "cuda" in device:
        wp.synchronize()
    reps = 5
    t0 = time.time()
    for _ in range(reps):
        gen.generate(E)
    if "cuda" in device:
        wp.synchronize()
    gen_ms = (time.time() - t0) / reps * 1e3

    def _mean(xs):
        return float(np.mean(xs)) if xs else float("nan")

    mean_compactness = _mean(compactness)
    comp_arr = np.array(compactness) if compactness else np.array([float("nan")])
    degenerate_rate = (
        compactness_degenerate / len(compactness) if compactness else float("nan")
    )
    shape_variety_pass = float(
        bool(compactness)
        and degenerate_rate < _COMPACTNESS_DEGENERATE_RATE_MAX
        and mean_compactness < _COMPACTNESS_DEGENERATE_THRESHOLD
    )

    return {
        "generator": name,
        "yield": float(valid.mean()),
        "pre_relax_self_intersection_rate": pre_self_int / E,
        "xpbd_displacement": (disp_sum / disp_pts) if disp_pts else float("nan"),
        "mean_length": _mean(lengths),
        "mean_compactness": mean_compactness,
        "compactness_p10": float(np.percentile(comp_arr, 10)),
        "compactness_p50": float(np.percentile(comp_arr, 50)),
        "compactness_p90": float(np.percentile(comp_arr, 90)),
        "compactness_degenerate_rate": degenerate_rate,
        "shape_variety_pass": shape_variety_pass,
        "mean_chicanes": _mean(chicanes),
        "straight_frac": _mean(straights),
        "peak_curvature": _mean(peak_k),
        "lap_time": _mean(lap_times),
        "gen_ms_per_call": gen_ms,
    }


def compare(names=None, seed_base=0, E=4096, base_spec=None,
            generator_params: "Mapping[str, Any] | None" = None) -> list:
    """One :func:`run_generator` row per generator (default: every registered one).

    ``generator_params`` maps a generator name to ITS ``generator_params`` (a Params
    instance or a mapping of its fields); generators left out run with ``None``. A
    name that is not compared raises ``ValueError`` (a typo would otherwise be
    silently ignored).
    """
    if base_spec is None:
        base_spec = presets.track(num_envs=E, device="cpu")
    if names is None:
        # Seed-dependent generators only (an ingestion generator, seeded=False, has no
        # random tracks to compare).
        names = [n for n in registry.available("generator")
                 if registry.describe("generator", n).seeded]
    names = list(names)
    per_generator = dict(generator_params or {})
    stray = sorted(set(per_generator) - set(names))
    if stray:
        raise ValueError(f"generator_params for generators that are not compared: {stray}; "
                         f"compared: {names}")
    return [run_generator(n, seed_base, E, base_spec, per_generator.get(n))
            for n in names]


def parse_generator_params(text: str) -> dict:
    """``--generator-params`` JSON: ``{"<generator>": {"<field>": value, ...}, ...}``
    (values as JSON gives them: the generator converts arrays and enum values by each
    field's annotation). Raises ``ValueError`` for any other shape."""
    data = json.loads(text)
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise ValueError('--generator-params must be a JSON object mapping a generator name '
                         'to an object of its fields, e.g. \'{"polar": {"polar_num_knots": 9}}\'')
    return {str(k): dict(v) for k, v in data.items()}


def format_table(rows) -> str:
    cols = ["generator", "yield", "pre_relax_self_intersection_rate", "xpbd_displacement",
            "mean_length", "mean_compactness", "compactness_p50", "compactness_degenerate_rate",
            "shape_variety_pass", "mean_chicanes", "straight_frac",
            "peak_curvature", "lap_time", "gen_ms_per_call"]
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [head, sep]
    for r in rows:
        cells = [str(r["generator"])] + [f"{r[c]:.4g}" for c in cols[1:]]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--generators", nargs="*", default=None)
    ap.add_argument("--generator-params", default=None, metavar="JSON",
                    help='per-generator generator_params, e.g. '
                         '\'{"polar": {"polar_num_knots": 9}}\'')
    a = ap.parse_args()
    try:
        gp = parse_generator_params(a.generator_params) if a.generator_params else None
    except ValueError as exc:
        ap.error(str(exc))
    spec = presets.track(device="cuda" if a.cuda else "cpu", num_envs=a.E)
    rows = compare(a.generators, seed_base=a.seed, E=a.E, base_spec=spec,
                   generator_params=gp)
    print(format_table(rows))
