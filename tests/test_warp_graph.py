"""CUDA-only: automatic CUDA graph capture in TrackGenerator.

``TrackGenerator.generate()`` on a CUDA device (outside any caller capture) captures the
pure-Warp pipeline (seed refresh -> generation -> resample -> relax -> inflate) into its own
``wp.Graph`` (``gen.graph``) on the first call, then replays it on every subsequent call.
The seed refresh (rng seeds -> pre-allocated seed buffer) is part of the graph, so every
replay reads the rng's CURRENT seeds.

This test constructs a ``TrackGenerator`` on ``cuda:0``, calls ``generate()`` twice (the
first captures, the second replays), and asserts:
  - Replayed Track == eager (positions allclose ~1e-4; valid/count exact; stable .ptr).
  - Buffers are reused: the same Track instance is returned on every call.

Capture needs a real GPU, so the whole module is skipped without CUDA.

Track fields are wp.array; test reads are wrapped with to_t() from _warp_compare.
"""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.slow,
]

import warp as wp  # noqa: E402
from tests._warp_compare import to_t  # noqa: E402
from track_gen import presets  # noqa: E402
from track_gen.pipeline import PipelineSpec  # noqa: E402
from track_gen.plugin import registry  # noqa: E402
from track_gen._facades.track_generator import TrackGenerator  # noqa: E402
from track_gen._kernels.rng_utils import PerEnvSeededRNG  # noqa: E402
from track_gen.results import Track  # noqa: E402

# Only capturable generators are exercised by the auto-capture-replay suite; a
# non-capturable generator runs eagerly and would attempt an illegal capture here.
# test_noncapturable_generators_excluded guards that they stay excluded. Every shipped
# generator is capturable (repulsive since its freeze became absorbing). describe() reads
# the flag of every registered Stage generator.
_ALL_GENERATORS = [
    n for n in registry.available("generator") if n != "external" and registry.describe("generator", n).capturable
]

# Per-generator config overrides: core fields stay flat, generator knobs go through
# generator_params (so an override never leaks into another generator's Params).
# repulsive's growth loop is O(E*N^2) per iteration and unrolls to ~4k graph nodes at the
# default stages; a reduced budget keeps capture cheap while still exercising every stage
# transition, resample and stall check.
_GEN_OVERRIDES = {
    "repulsive": dict(num_points=64, generator_params={"repulsive_stages": (16, 32, 64)}),
}


def _spec(E: int, relax_iters: int = 20, generator: str = "bezier",
          relax_extra: dict | None = None) -> PipelineSpec:
    # Modest iters keep the test fast; the capture mechanism is independent of count.
    # constant_spacing is the only supported mode; n_max large enough for every env.
    relax_params = {"relax_iters": relax_iters}
    if relax_extra:
        relax_params.update(relax_extra)
    return presets.track(
        num_envs=E, device="cuda:0", spacing=0.6, n_max=256,
        relax=("xpbd", relax_params),
        generator=generator, **_GEN_OVERRIDES.get(generator, {}),
    )


def _make_rng(E: int, seed: int) -> PerEnvSeededRNG:
    return PerEnvSeededRNG(seeds=seed, num_envs=E, device="cuda:0")


def _clone_track(t: Track) -> dict:
    """Clone all Track fields from wp.arrays into regular tensors for comparison."""
    return {
        "center": wp.to_torch(t.center).clone(),
        "outer": wp.to_torch(t.outer).clone(),
        "inner": wp.to_torch(t.inner).clone(),
        "tangent": wp.to_torch(t.tangent).clone(),
        "normal": wp.to_torch(t.normal).clone(),
        "arclen": wp.to_torch(t.arclen).clone(),
        "length": wp.to_torch(t.length).clone(),
        "valid": wp.to_torch(t.valid).clone(),
        "count": wp.to_torch(t.count).clone(),
    }


def _track_allclose(got: Track, ref: dict, atol=1e-4):
    """Assert got == ref field-by-field (Track with wp.array fields vs cloned dict)."""
    E_Nmax = to_t(got.valid).shape[0]   # E
    center_flat_size = to_t(got.center).shape[0]  # E*N_max
    N_max = center_flat_size // E_Nmax

    assert torch.equal(to_t(got.valid), ref["valid"]), "valid mask differs"
    assert torch.equal(to_t(got.count), ref["count"]), "count differs"

    got_center = wp.to_torch(got.center).view(E_Nmax, N_max, 3)
    ref_center = ref["center"].view(E_Nmax, N_max, 3)
    assert torch.equal(torch.isnan(got_center), torch.isnan(ref_center)), "NaN pattern differs"

    for name in ("center", "outer", "inner", "tangent", "normal", "arclen"):
        if name == "arclen":
            a = torch.nan_to_num(wp.to_torch(getattr(got, name)).view(E_Nmax, N_max))
            b = torch.nan_to_num(ref[name].view(E_Nmax, N_max))
        else:
            a = torch.nan_to_num(wp.to_torch(getattr(got, name)).view(E_Nmax, N_max, 3))
            b = torch.nan_to_num(ref[name].view(E_Nmax, N_max, 3))
        assert torch.allclose(a, b, atol=atol), \
            f"{name} mismatch, max err {(a - b).abs().max().item():.3e}"
    la = torch.nan_to_num(to_t(got.length))
    lb = torch.nan_to_num(ref["length"])
    assert torch.allclose(la, lb, atol=1e-3), \
        f"length mismatch, max err {(la - lb).abs().max().item():.3e}"


def test_noncapturable_generators_excluded():
    """Non-capturable generators must not enter the auto-capture parametrization."""
    noncapturable = [
        n for n in registry.available("generator")
        if not registry.describe("generator", n).capturable
    ]
    for n in noncapturable:
        assert n not in _ALL_GENERATORS, (
            f"non-capturable generator {n!r} must be excluded from the capture suite"
        )


@pytest.mark.parametrize("gen_name", _ALL_GENERATORS)
def test_autocapture_replay_matches_eager(gen_name: str):
    """First generate() captures; second generate() replays; result == eager _run()."""
    # (construction already ran one real eager pass; it never self-captures)
    E = 64
    spec = _spec(E, generator=gen_name)

    # Build an eager reference using gen._run() directly (same seeds as the captured run).
    rng = _make_rng(E, seed=42)
    gen = TrackGenerator(spec, rng)

    # Seed the buffer and run eager once for the reference.
    wp.copy(gen.program.seed, rng.seeds_warp)
    gen._run()
    wp.synchronize()
    ref = _clone_track(gen._track)
    # Poison the outputs: the replay below must rewrite every field.
    for name in ref:
        wp.to_torch(getattr(gen._track, name)).fill_(-7)
    torch.cuda.synchronize()

    # First generate() call: captures the graph (internally), replays, returns self._track.
    # Seeds have not changed so results should match.
    assert gen.graph is None
    track_a = gen.generate(E)
    assert gen.graph is not None
    torch.cuda.synchronize()

    # track_a should equal the eager reference (same seeds, same pipeline).
    _track_allclose(track_a, ref)

    # Second call: replays (graph already captured). The rng seeds haven't changed so
    # the result must be bit-identical to the first call.
    ptr_before = track_a.center.ptr
    track_b = gen.generate(E)
    torch.cuda.synchronize()

    # Stable pointers: same Track instance returned.
    assert track_b is track_a, "generate() must return the same Track instance"
    assert track_b.center.ptr == ptr_before, "center.ptr changed between calls"

    # Replay matches reference.
    _track_allclose(track_b, ref)


def test_autocapture_replay_matches_eager_with_odd_relax_iters():
    """Odd XPBD iteration counts keep the graph-captured ping-pong final copy correct."""
    E = 16
    spec = _spec(E, relax_iters=21)
    rng = _make_rng(E, seed=84)
    gen = TrackGenerator(spec, rng)

    wp.copy(gen.program.seed, rng.seeds_warp)
    gen._run()
    wp.synchronize()
    ref = _clone_track(gen._track)

    track = gen.generate(E)
    torch.cuda.synchronize()
    _track_allclose(track, ref)


def test_autocapture_replay_matches_eager_with_cached_separation():
    """Cached XPBD separation keeps graph replay equivalent to eager execution."""
    E = 16
    spec = _spec(E, relax_iters=9,
                 relax_extra={"relax_sep_every": 3, "relax_sep_cache_slots": 8,
                              "relax_sep_cache_skin": 0.0})
    rng = _make_rng(E, seed=126)
    gen = TrackGenerator(spec, rng)

    wp.copy(gen.program.seed, rng.seeds_warp)
    gen._run()
    wp.synchronize()
    ref = _clone_track(gen._track)

    track = gen.generate(E)
    torch.cuda.synchronize()
    _track_allclose(track, ref)


def test_eager_path_unaffected():
    """generate() on cuda returns full-size buffers."""
    E = 16
    spec = _spec(E)
    rng = _make_rng(E, seed=7)
    gen = TrackGenerator(spec, rng)
    t = gen.generate(E)
    torch.cuda.synchronize()
    center_t = wp.to_torch(t.center)
    assert center_t.shape[0] == E * spec.batch.n_max, \
        f"center flat size mismatch: {center_t.shape[0]} != {E * spec.batch.n_max}"


def test_captured_graph_reads_live_seed_buffer():
    """Captured graph reads the rng's live seeds, not a baked copy of them.

    Build an eager reference for seed-set B (rngB), capture genA with seed-set A,
    then reseed genA's rng IN PLACE with seed-set B and replay the captured graph
    directly. The graph starts with the device copy rng seeds -> seed buffer, so
    genA's output after the replay must match the seed-B eager reference. A bug that
    bakes seeds into the graph at capture time (or keeps the seed refresh outside the
    graph) would produce the seed-A result instead and fail this test.
    """
    E = 32
    spec = _spec(E)

    # Build eager reference for seed-set B.
    rngB = _make_rng(E, seed=999)
    genB = TrackGenerator(spec, rngB)
    wp.copy(genB.program.seed, rngB.seeds_warp)
    genB._run()
    wp.synchronize()
    ref_b = _clone_track(genB._track)

    # Capture genA with seed-set A (different seeds).
    rngA = _make_rng(E, seed=111)
    genA = TrackGenerator(spec, rngA)
    genA.generate(E)  # first call: captures genA.graph with seed-set A
    torch.cuda.synchronize()
    assert genA.graph is not None

    # Reseed genA's rng in place with seed-set B and replay the captured graph.
    rngA.set_seeds_warp(rngB.seeds_warp, None)
    wp.capture_launch(genA.graph)
    wp.synchronize()

    # genA's Track must now match the seed-B eager reference.
    _track_allclose(genA._track, ref_b, atol=1e-4)
    assert torch.equal(wp.to_torch(genA._track.valid), ref_b["valid"]), \
        "valid mask must match seed-B reference after seed-buffer overwrite"
    assert torch.equal(wp.to_torch(genA._track.count), ref_b["count"]), \
        "count must match seed-B reference after seed-buffer overwrite"
