"""Analytic annulus + aliasing tests for track_gen.checkpoints."""
from __future__ import annotations

import numpy as np
import pytest

from tests._collision_fixtures import annulus_polylines, make_annulus_track

N = 512
N_MAX = N + 8
RC, RI, RO = 1.0, 0.7, 1.3  # annulus fixture center/inner/outer radii


def _center_perimeter(track, e=0):
    m = int(track.count.numpy()[e])
    center = track.center.numpy().reshape(-1, N_MAX, 3)[e, :m, :2]
    seg = np.linalg.norm(np.roll(center, -1, axis=0) - center, axis=1)
    return float(seg.sum())


def test_import_surface():
    import track_gen
    from track_gen.checkpoints import CheckpointSampler, CheckpointSet  # noqa: F401
    assert "checkpoints" in track_gen.__all__


def test_sampler_snap_count_and_positions_on_centerline():
    from track_gen.checkpoints import CheckpointSampler
    track = make_annulus_track(E=1, n=N)
    spacing = 0.8  # coarse: gate-like checkpoint counts
    sampler = CheckpointSampler(track, spacing=spacing)
    cps = sampler.sample()
    perim = _center_perimeter(track)
    n = int(cps.count.numpy()[0])
    assert n == int(round(perim / spacing))
    np.testing.assert_allclose(sampler.step.numpy()[0], perim / n, rtol=1e-5)
    pos = cps.position.numpy().reshape(-1, 3)[:n]
    assert np.all(pos[:, 2] == 0.0)
    np.testing.assert_allclose(np.linalg.norm(pos[:, :2], axis=1), RC, atol=2e-3)


def test_crossing_segments_are_road_cross_sections():
    from track_gen.checkpoints import CheckpointSampler
    track = make_annulus_track(E=1, n=N)
    cps = CheckpointSampler(track, spacing=0.8).sample()
    n = int(cps.count.numpy()[0])
    left = cps.left.numpy().reshape(-1, 3)[:n, :2]
    right = cps.right.numpy().reshape(-1, 3)[:n, :2]
    pos = cps.position.numpy().reshape(-1, 3)[:n, :2]
    tang = cps.tangent.numpy().reshape(-1, 3)[:n, :2]
    up_half = cps.up_half.numpy()[:n]
    assert np.all(up_half >= 1.0e29)  # track cross-sections: unbounded (_BIG)
    # left on the inner circle, right on the outer circle, radially aligned
    # with the checkpoint position (annulus: cross-sections are radial).
    np.testing.assert_allclose(np.linalg.norm(left, axis=1), RI, atol=2e-3)
    np.testing.assert_allclose(np.linalg.norm(right, axis=1), RO, atol=2e-3)
    radial = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    np.testing.assert_allclose(left, RI * radial, atol=5e-3)
    np.testing.assert_allclose(right, RO * radial, atol=5e-3)
    # tangent unit, perpendicular to radial (CCW travel direction).
    np.testing.assert_allclose(np.linalg.norm(tang, axis=1), 1.0, atol=1e-5)
    assert np.abs((tang * radial).sum(axis=1)).max() < 0.02


def test_nan_padding_and_degenerate_env():
    from track_gen.checkpoints import CheckpointSampler
    track = make_annulus_track(E=2, n=N, counts=[N, 2])
    sampler = CheckpointSampler(track, spacing=0.8, max_checkpoints=32)
    cps = sampler.sample()
    counts = cps.count.numpy()
    assert counts[0] > 0 and counts[1] == 0
    M = sampler._M
    pos = cps.position.numpy().reshape(-1, 3)
    assert np.all(np.isnan(pos[counts[0]:M]))       # env 0 tail
    assert np.all(np.isnan(pos[M:2 * M]))           # env 1: all NaN
    up_half = cps.up_half.numpy()
    assert np.all(np.isnan(up_half[counts[0]:M]))
    assert np.all(np.isnan(up_half[M:2 * M]))


def test_from_gates_is_zero_copy_alias():
    import warp as wp
    from track_gen import GateGenerator, PerEnvSeededRNG, presets
    from track_gen.checkpoints import CheckpointSet
    E = 2
    spec = presets.gates(num_envs=E, device="cpu", gate_width=0.05)
    gen = GateGenerator(spec, PerEnvSeededRNG(seeds=5, num_envs=E, device="cpu"))
    seq = gen.generate()
    cps = CheckpointSet.from_gates(seq)
    # Zero-copy: same underlying buffers, not copies.
    assert cps.position.ptr == seq.position.ptr
    assert cps.left.ptr == seq.left.ptr
    assert cps.right.ptr == seq.right.ptr
    # from_gates aliases the gate's pose forward (physical plane normal) as the
    # checkpoint tangent, not the 3D spline tangent.
    assert cps.tangent.ptr == seq.forward.ptr
    assert cps.up_half.ptr == seq.half_size.ptr
    assert cps.count.ptr == seq.count.ptr
    # Mutating the gate buffer is visible through the set (aliasing contract).
    wp.copy(seq.position, wp.zeros_like(seq.position))
    assert float(np.nanmax(np.abs(cps.position.numpy()))) == 0.0


def test_sampler_validation_and_derivation():
    import warp as wp
    from track_gen.checkpoints import CheckpointSampler
    track = make_annulus_track(E=1, n=N)
    with pytest.raises(ValueError, match="spacing"):
        CheckpointSampler(track, spacing=0.0)
    with pytest.raises(ValueError, match="spacing"):
        CheckpointSampler(track, spacing=float("nan"))
    with pytest.raises(ValueError, match="max_checkpoints"):
        CheckpointSampler(track, spacing=0.8, max_checkpoints=2)
    perim = _center_perimeter(track)
    sampler = CheckpointSampler(track, spacing=0.8)
    assert sampler._M == max(3, int(np.ceil(1.5 * perim / 0.8)))
    wp.copy(track.valid, wp.zeros(1, dtype=wp.int32, device="cpu"))
    with pytest.raises(ValueError, match="max_checkpoints"):
        CheckpointSampler(track, spacing=0.8)


def test_max_valid_perimeter_edge_cases():
    import warp as wp
    from track_gen._types.runtime import _max_valid_perimeter

    # Unit square (perimeter 4.0) in env 0, invalid larger square in env 1,
    # count < 3 in env 2, count > n_max in env 3 (clamped to n_max = 4).
    E, n_max = 4, 4
    sq1 = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    sq2 = sq1 * 5.0  # perimeter 20.0, but invalid -> ignored
    sq3 = sq1 * 2.0  # perimeter 8.0, count = 2 (< 3) -> ignored
    sq4 = sq1 * 1.5  # perimeter 6.0, count = 99 (> n_max) -> clamped to 4 -> 6.0
    pts = wp.array(np.concatenate([sq1, sq2, sq3, sq4], axis=0), dtype=wp.vec3f, device="cpu")
    cnt = wp.array(np.array([4, 4, 2, 99], dtype=np.int32), dtype=wp.int32, device="cpu")
    val = wp.array(np.array([1, 0, 1, 1], dtype=np.int32), dtype=wp.int32, device="cpu")
    assert _max_valid_perimeter(pts, cnt, val, E, n_max) == pytest.approx(6.0, abs=1e-5)

    # All-invalid batch returns 0.0
    val_zero = wp.zeros(E, dtype=wp.int32, device="cpu")
    assert _max_valid_perimeter(pts, cnt, val_zero, E, n_max) == 0.0

    # All count < 3 returns 0.0
    cnt_small = wp.array(np.array([0, 1, 2, 2], dtype=np.int32), dtype=wp.int32, device="cpu")
    val_all = wp.ones(E, dtype=wp.int32, device="cpu")
    assert _max_valid_perimeter(pts, cnt_small, val_all, E, n_max) == 0.0

