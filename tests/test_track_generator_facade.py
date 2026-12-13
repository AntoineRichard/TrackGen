import pytest
import torch

pytest.importorskip("warp")

from tests._warp_compare import to_t
from track_gen import PerEnvSeededRNG, Track, TrackGenerator, presets


def _make_rng(num_envs, device="cpu"):
    import warp as wp
    wp.init()
    return PerEnvSeededRNG(seeds=0, num_envs=num_envs, device=device)


def test_bezier_path_returns_track_with_aligned_boundaries():
    E, n_max = 4, 128
    spec = presets.track(
        generator="bezier", num_envs=E, num_points=64, n_max=n_max, device="cpu"
    )
    rng = _make_rng(E)
    gen = TrackGenerator(spec, rng)

    track = gen.generate(E)

    assert isinstance(track, Track)
    outer_t = to_t(track.outer).view(E, n_max, 3)[..., :2]
    center_t = to_t(track.center).view(E, n_max, 3)[..., :2]
    inner_t = to_t(track.inner).view(E, n_max, 3)[..., :2]
    assert outer_t.shape == (E, n_max, 2)
    assert center_t.shape == (E, n_max, 2)
    assert inner_t.shape == (E, n_max, 2)
    valid_t = to_t(track.valid).bool()
    assert valid_t.shape == (E,)
    assert valid_t.dtype == torch.bool

    count_t = to_t(track.count)
    assert count_t.shape == (E,)
    assert torch.all(count_t >= 1)
    assert torch.all(count_t <= n_max)

    for e in range(E):
        c = int(count_t[e])
        finite_center = torch.isfinite(center_t[e]).all(dim=-1)
        finite_outer = torch.isfinite(outer_t[e]).all(dim=-1)
        finite_inner = torch.isfinite(inner_t[e]).all(dim=-1)
        assert torch.equal(finite_center, finite_outer)
        assert torch.equal(finite_center, finite_inner)
        assert torch.all(finite_center[:c])
        assert not torch.any(finite_center[c:])


def test_fourier_generator_rejected():
    spec = presets.track(generator="fourier", num_envs=4, num_points=64, device="cpu")
    rng = _make_rng(4)
    with pytest.raises(ValueError):
        TrackGenerator(spec, rng)


def test_unknown_generator_raises():
    spec = presets.track(generator="spline", num_envs=2, device="cpu")
    rng = _make_rng(2)
    with pytest.raises(ValueError):
        TrackGenerator(spec, rng)


def test_generate_reuses_output_buffers():
    import warp as wp

    E = 8
    spec = presets.track(num_envs=E, num_points=64, n_max=128, device="cpu")
    rng = _make_rng(E)
    gen = TrackGenerator(spec, rng)

    t1 = gen.generate(E)
    p1 = t1.center.ptr
    view = wp.to_torch(t1.center)
    view.fill_(-999.0)

    t2 = gen.generate(E)

    assert t2 is t1, "generate() must return the same Track object every call"
    assert t2.center.ptr == p1, "center buffer pointer must be stable across calls"
    view2 = wp.to_torch(t2.center)
    assert view.data_ptr() == view2.data_ptr()
    assert not torch.all(view == -999.0)


def test_relax_solver_and_elevation_resolve_through_the_registry():
    rng = _make_rng(4)
    for name in ("energy", "tp_sobolev", "bogus"):
        with pytest.raises(ValueError, match=f"unknown relax '{name}'"):
            TrackGenerator(presets.track(relax=name, num_envs=4, device="cpu"), rng)
    with pytest.raises(ValueError, match="unknown elevation 'bogus'"):
        TrackGenerator(presets.track(elevation="bogus", num_envs=4, device="cpu"), rng)
    gen = TrackGenerator(presets.track(relax=None, num_envs=4, device="cpu"), rng)
    assert gen.program._kinds["relax"] == ("relax", "none")


def test_rng_seed_count_mismatch_raises():
    spec = presets.track(num_envs=4, device="cpu")
    rng = _make_rng(3)
    with pytest.raises(ValueError, match="num_envs"):
        TrackGenerator(spec, rng)


def test_generate_wrong_batch_raises():
    E = 4
    spec = presets.track(num_envs=E, device="cpu")
    rng = _make_rng(E)
    gen = TrackGenerator(spec, rng)
    with pytest.raises(ValueError):
        gen.generate(E + 1)


def test_generate_rejects_sequence_ids():
    E = 4
    spec = presets.track(num_envs=E, device="cpu")
    rng = _make_rng(E)
    gen = TrackGenerator(spec, rng)
    with pytest.raises(TypeError, match="does not accept explicit environment ids"):
        gen.generate([0, 1, 2, 3])


def test_generate_accepts_numpy_int_and_rejects_bool():
    import numpy as np

    E, n_max = 2, 64
    spec = presets.track(
        generator="bezier", num_envs=E, num_points=64, n_max=n_max, device="cpu"
    )
    gen = TrackGenerator(spec, _make_rng(E))
    gen.generate(np.int64(E))
    with pytest.raises(TypeError):
        gen.generate(True)


def test_facades_check_family_and_rng_type_before_topology():
    from track_gen import GateGenerator
    from track_gen.course import Course
    from track_gen.pipeline import BatchSpec, PipelineSpec, StageRef

    empty_gate_spec = PipelineSpec(BatchSpec(4, "cpu", 64, max_gates=8), ())
    with pytest.raises(ValueError, match="GateGenerator"):
        TrackGenerator(empty_gate_spec)

    empty_track_spec = PipelineSpec(BatchSpec(4, "cpu", 64), ())
    with pytest.raises(ValueError, match="TrackGenerator"):
        GateGenerator(empty_track_spec)

    with pytest.raises(TypeError, match="PerEnvSeededRNG"):
        TrackGenerator(presets.track(num_envs=4, device="cpu"), rng=123)

    with pytest.raises(TypeError, match="PerEnvSeededRNG"):
        GateGenerator(presets.gates(num_envs=4, device="cpu"), rng=123)

    # Hand-built gate PipelineSpec with gate_frames.default omitting gate_width
    # defaults to gate_width=0.0 and must be rejected by Course.gates before allocating.
    spec_default_width = presets.gates(num_envs=4, device="cpu", gate_width=0.1).replace(
        "gate_frames", StageRef("gate_frames", "default")
    )
    with pytest.raises(ValueError, match="gate_width > 0"):
        Course.gates(spec_default_width)

