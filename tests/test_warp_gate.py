import pytest
import torch

pytest.importorskip("warp")

from track_gen import Layout
from track_gen._kernels import warp_gate
from tests._warp_compare import to_t


def _manual_sequence(E=1, G=4):
    return warp_gate.alloc_gate_sequence(Layout(E, G, "cpu"))


def _staging(E=1, G=4):
    """Vec2f staging buffer + count array for the 2D ordering/relax kernels."""
    import warp as wp

    pos2 = wp.empty(E * G, dtype=wp.vec2f, device="cpu")
    count = wp.zeros(E, dtype=wp.int32, device="cpu")
    return pos2, count


def test_finalize_computes_frames_and_endpoints():
    gates = _manual_sequence()
    pos = to_t(gates.position).view(1, 4, 3)
    tan = to_t(gates.tangent).view(1, 4, 3)
    count = to_t(gates.count)
    pos[0, 0] = torch.tensor([0.0, 0.0, 0.0])
    pos[0, 1] = torch.tensor([2.0, 0.0, 0.0])
    tan[0, 0] = torch.tensor([1.0, 0.0, 0.0])
    tan[0, 1] = torch.tensor([1.0, 0.0, 0.0])
    count[0] = 2

    warp_gate.finalize_gate_sequence(gates, gate_width=2.0, gate_radius=0.0, min_gates=2)

    left = to_t(gates.left).view(1, 4, 3)
    right = to_t(gates.right).view(1, 4, 3)
    orient = to_t(gates.orientation).view(1, 4, 4)
    half = to_t(gates.half_size).view(1, 4)
    valid = to_t(gates.valid).bool()
    # +x forward: roll-free frame is the identity quat; left axis is +y.
    assert torch.allclose(left[0, 0], torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)
    assert torch.allclose(right[0, 0], torch.tensor([0.0, -1.0, 0.0]), atol=1e-6)
    assert torch.allclose(orient[0, 0], torch.tensor([0.0, 0.0, 0.0, 1.0]),
                          atol=1e-6)
    assert torch.allclose(half[0, :2], torch.full((2,), 1.0), atol=1e-6)
    assert valid.tolist() == [True]
    assert torch.isnan(left[0, 2:]).all()
    assert torch.isnan(orient[0, 2:]).all()
    assert torch.isnan(half[0, 2:]).all()


def test_finalize_invalidates_nonfinite_endpoints():
    gates = _manual_sequence()
    pos = to_t(gates.position).view(1, 4, 3)
    tan = to_t(gates.tangent).view(1, 4, 3)
    count = to_t(gates.count)
    pos[0, 0] = torch.tensor([0.0, 0.0, 0.0])
    pos[0, 1] = torch.tensor([2.0, 0.0, 0.0])
    tan[0, 0] = torch.tensor([1.0, 0.0, 0.0])
    tan[0, 1] = torch.tensor([1.0, 0.0, 0.0])
    count[0] = 2

    warp_gate.finalize_gate_sequence(
        gates,
        gate_width=float("nan"),
        gate_radius=0.0,
        min_gates=2,
    )

    assert to_t(gates.valid).bool().tolist() == [False]


def test_finalize_invalidates_zero_tangent_even_without_gate_radius():
    gates = _manual_sequence()
    pos = to_t(gates.position).view(1, 4, 3)
    tan = to_t(gates.tangent).view(1, 4, 3)
    count = to_t(gates.count)
    pos[0, 0] = torch.tensor([0.0, 0.0, 0.0])
    pos[0, 1] = torch.tensor([2.0, 0.0, 0.0])
    tan[0, :2] = torch.zeros(2, 3)
    count[0] = 2

    warp_gate.finalize_gate_sequence(gates, gate_width=0.0, gate_radius=0.0, min_gates=2)

    assert to_t(gates.valid).bool().tolist() == [False]


def test_finalize_invalidates_too_close_gate_centres():
    gates = _manual_sequence()
    pos = to_t(gates.position).view(1, 4, 3)
    tan = to_t(gates.tangent).view(1, 4, 3)
    count = to_t(gates.count)
    pos[0, 0] = torch.tensor([0.0, 0.0, 0.0])
    pos[0, 1] = torch.tensor([0.01, 0.0, 0.0])
    tan[0, :2] = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    count[0] = 2

    warp_gate.finalize_gate_sequence(gates, min_gates=2, gate_radius=0.025)

    assert to_t(gates.valid).bool().tolist() == [False]


def test_finalize_uses_gate_radius_as_sphere_distance():
    gates = _manual_sequence()
    pos = to_t(gates.position).view(1, 4, 3)
    tan = to_t(gates.tangent).view(1, 4, 3)
    count = to_t(gates.count)
    pos[0, 0] = torch.tensor([0.0, 0.0, 0.0])
    pos[0, 1] = torch.tensor([0.15, 0.0, 0.0])
    tan[0, :2] = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    count[0] = 2

    warp_gate.finalize_gate_sequence(
        gates,
        min_gates=2,
        gate_radius=0.1,
    )

    assert to_t(gates.valid).bool().tolist() == [False]


def test_finalize_invalidates_crossing_gate_segments():
    gates = _manual_sequence()
    pos = to_t(gates.position).view(1, 4, 3)
    tan = to_t(gates.tangent).view(1, 4, 3)
    count = to_t(gates.count)
    pos[0, 0] = torch.tensor([0.0, 0.0, 0.0])
    pos[0, 1] = torch.tensor([0.0, 0.5, 0.0])
    tan[0, 0] = torch.tensor([1.0, 0.0, 0.0])
    tan[0, 1] = torch.tensor([0.0, 1.0, 0.0])
    count[0] = 2

    warp_gate.finalize_gate_sequence(gates, min_gates=2, gate_width=2.0, gate_radius=0.0)

    assert to_t(gates.valid).bool().tolist() == [False]


def _order(seeds, src, src_stride, count, max_gates, ordering, keys, dst):
    """The launch of the ``order.<ordering>`` stage (roadmap PR11 deleted the closed-set
    ``warp_gate.order_points`` dispatch; the kernels are unchanged)."""
    from track_gen.exec import LaunchContext
    from track_gen.ops.geometry import _angle_sort_launch

    ctx = LaunchContext.for_call(str(dst.device))
    E, A, G = int(count.shape[0]), int(src_stride), int(max_gates)
    if ordering == "raw":
        ctx.launch(warp_gate._order_raw_k, E * G, [src, A, count, G, dst])
    elif ordering == "ccw":
        _angle_sort_launch(ctx, src, A, count, G, keys, dst, 0)
    else:
        assert ordering == "random_pairs"
        ctx.launch(warp_gate._order_random_pairs_k, E,
                   [seeds, src, A, count, G, int(warp_gate._ORDER_SALT), keys, dst])


def test_order_points_ccw_sorts_by_centroid_angle():
    import warp as wp

    count = wp.array([4], dtype=wp.int32, device="cpu")
    seeds = wp.array([123], dtype=wp.int32, device="cpu")
    src = wp.array(
        [wp.vec2f(1.0, 0.0), wp.vec2f(0.0, 0.0), wp.vec2f(1.0, 1.0), wp.vec2f(0.0, 1.0)],
        dtype=wp.vec2f,
        device="cpu",
    )
    keys = wp.empty(4, dtype=wp.float32, device="cpu")
    out = wp.empty(4, dtype=wp.vec2f, device="cpu")

    _order(seeds, src, 4, count, 4, "ccw", keys, out)

    expected = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    assert torch.equal(to_t(out), expected)


def test_order_points_random_pairs_preserves_pair_adjacency_and_singleton():
    import warp as wp

    count = wp.array([5], dtype=wp.int32, device="cpu")
    seeds = wp.array([123], dtype=wp.int32, device="cpu")
    src = wp.array(
        [
            wp.vec2f(10.0, 0.0),
            wp.vec2f(10.0, 1.0),
            wp.vec2f(20.0, 0.0),
            wp.vec2f(20.0, 1.0),
            wp.vec2f(30.0, 0.0),
            wp.vec2f(99.0, 99.0),
        ],
        dtype=wp.vec2f,
        device="cpu",
    )
    keys = wp.empty(6, dtype=wp.float32, device="cpu")
    out_a = wp.empty(6, dtype=wp.vec2f, device="cpu")
    out_b = wp.empty(6, dtype=wp.vec2f, device="cpu")

    _order(seeds, src, 6, count, 6, "random_pairs", keys, out_a)
    _order(seeds, src, 6, count, 6, "random_pairs", keys, out_b)

    ordered = to_t(out_a)
    ordered_b = to_t(out_b)
    assert torch.equal(ordered[:5], ordered_b[:5])
    assert torch.isnan(ordered[5]).all()
    assert torch.isnan(ordered_b[5]).all()
    for pair_id in (10.0, 20.0):
        idx = torch.where(ordered[:, 0] == pair_id)[0]
        assert idx.numel() == 2
        assert abs(int(idx[0]) - int(idx[1])) == 1
    assert torch.where(ordered[:, 0] == 30.0)[0].numel() == 1


def test_normalize_positions_centers_scales_and_pads():
    pos2, count_wp = _staging()
    pos = to_t(pos2).view(1, 4, 2)
    count = to_t(count_wp)
    pos[0, 0] = torch.tensor([0.0, 0.0])
    pos[0, 1] = torch.tensor([2.0, 0.0])
    pos[0, 2] = torch.tensor([1.0, 1.0])
    count[0] = 3

    warp_gate.normalize_positions(pos2, 4, count_wp, 4.0)

    out = to_t(pos2).view(1, 4, 2)
    expected = torch.tensor([[-2.0, -1.0], [2.0, -1.0], [0.0, 1.0]])
    assert torch.allclose(out[0, :3], expected, atol=1e-6)
    assert torch.isnan(out[0, 3]).all()


def test_relax_gate_spheres_separates_overlapping_centres():
    pos2, count_wp = _staging()
    pos = to_t(pos2).view(1, 4, 2)
    count = to_t(count_wp)
    pos[0, 0] = torch.tensor([0.0, 0.0])
    pos[0, 1] = torch.tensor([0.01, 0.0])
    count[0] = 2

    warp_gate.relax_gate_spheres(pos2, 4, count_wp, 0.25, 1)

    out = to_t(pos2).view(1, 4, 2)
    dist = torch.linalg.norm(out[0, 1] - out[0, 0])
    assert dist >= 0.25 - 1e-6
    assert torch.allclose(out[0, :2].mean(dim=0), torch.tensor([0.005, 0.0]), atol=1e-6)


def test_relax_gate_spheres_handles_coincident_centres_deterministically():
    pos2, count_wp = _staging()
    pos = to_t(pos2).view(1, 4, 2)
    count = to_t(count_wp)
    pos[0, 0] = torch.tensor([0.0, 0.0])
    pos[0, 1] = torch.tensor([0.0, 0.0])
    count[0] = 2

    warp_gate.relax_gate_spheres(pos2, 4, count_wp, 0.2, 1)

    out = to_t(pos2).view(1, 4, 2)
    assert torch.isfinite(out[0, :2]).all()
    dist = torch.linalg.norm(out[0, 1] - out[0, 0])
    assert dist >= 0.2 - 1e-6


def test_relax_gate_spheres_needs_multiple_passes_for_three_gate_cluster():
    target = 0.2

    def run(iterations):
        pos2, count_wp = _staging()
        pos = to_t(pos2).view(1, 4, 2)
        count = to_t(count_wp)
        pos[0, 0] = torch.tensor([0.0, 0.0])
        pos[0, 1] = torch.tensor([0.01, 0.0])
        pos[0, 2] = torch.tensor([0.0, 0.01])
        count[0] = 3
        warp_gate.relax_gate_spheres(pos2, 4, count_wp, target, iterations)
        out = to_t(pos2).view(1, 4, 2)[0, :3]
        dist = torch.cdist(out, out)
        return dist[dist > 0].min()

    assert run(1) < target - 1e-3
    assert run(8) >= target - 1e-6


def test_tangents_from_positions_uses_wrapped_central_difference():
    gates = _manual_sequence()
    pos = to_t(gates.position).view(1, 4, 3)
    count = to_t(gates.count)
    pos[0] = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                           [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    count[0] = 4

    warp_gate.tangents_from_positions(gates.position, gates.tangent, 4, gates.count)

    tangent = to_t(gates.tangent).view(1, 4, 3)
    expected = torch.tensor([[1.0, -1.0, 0.0], [1.0, 1.0, 0.0],
                             [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]])
    assert torch.allclose(tangent[0], expected, atol=1e-6)


def test_two_gate_tangents_are_nonzero_and_finalize_valid():
    gates = _manual_sequence()
    pos = to_t(gates.position).view(1, 4, 3)
    count = to_t(gates.count)
    pos[0, 0] = torch.tensor([0.0, 0.0, 0.0])
    pos[0, 1] = torch.tensor([2.0, 0.0, 0.0])
    count[0] = 2

    warp_gate.tangents_from_positions(gates.position, gates.tangent, 4, gates.count)
    warp_gate.finalize_gate_sequence(gates, gate_width=2.0, gate_radius=0.0, min_gates=2)

    tangent = to_t(gates.tangent).view(1, 4, 3)
    left = to_t(gates.left).view(1, 4, 3)
    right = to_t(gates.right).view(1, 4, 3)
    assert to_t(gates.valid).bool().tolist() == [True]
    assert torch.allclose(tangent[0, 0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(tangent[0, 1], torch.tensor([-1.0, 0.0, 0.0]), atol=1e-6)
    assert torch.isfinite(left[0, :2]).all()
    assert torch.isfinite(right[0, :2]).all()
    endpoint_width = torch.linalg.norm(left[0, :2] - right[0, :2], dim=-1)
    assert torch.allclose(endpoint_width, torch.full((2,), 2.0), atol=1e-6)


def test_order_points_raw_ccw_and_random_pairs_are_deterministic():
    import warp as wp

    count = wp.array([4], dtype=wp.int32, device="cpu")
    seeds = wp.array([123], dtype=wp.int32, device="cpu")
    src = wp.array(
        [wp.vec2f(0.0, 0.0), wp.vec2f(0.0, 1.0), wp.vec2f(1.0, 0.0), wp.vec2f(1.0, 1.0)],
        dtype=wp.vec2f,
        device="cpu",
    )
    keys = wp.empty(4, dtype=wp.float32, device="cpu")
    out_raw = wp.empty(4, dtype=wp.vec2f, device="cpu")
    out_rand_a = wp.empty(4, dtype=wp.vec2f, device="cpu")
    out_rand_b = wp.empty(4, dtype=wp.vec2f, device="cpu")

    _order(seeds, src, 4, count, 4, "raw", keys, out_raw)
    _order(seeds, src, 4, count, 4, "random_pairs", keys, out_rand_a)
    _order(seeds, src, 4, count, 4, "random_pairs", keys, out_rand_b)

    assert torch.equal(to_t(out_raw), to_t(src))
    assert torch.equal(to_t(out_rand_a), to_t(out_rand_b))


def test_finalize_with_persistent_buffers_allocates_nothing(monkeypatch):
    """The capturable call form (persistent ``fallbacks`` + ``width_buf``, no ``fail=``)
    allocates nothing: the fail bits go to ``gates.fail_mask``."""
    import numpy as np
    import warp as wp

    gates = _manual_sequence(E=2, G=4)
    pos = to_t(gates.position).view(2, 4, 3)
    tan = to_t(gates.tangent).view(2, 4, 3)
    for e in range(2):
        pos[e, 0] = torch.tensor([0.0, 0.0, 0.0])
        pos[e, 1] = torch.tensor([2.0, 0.0, 0.0])
        tan[e, :2] = torch.tensor([1.0, 0.0, 0.0])
    to_t(gates.count)[:] = torch.tensor([2, 1], dtype=torch.int32)
    fallbacks = wp.zeros(2, dtype=wp.int32, device="cpu")
    width_buf = wp.full(2, 0.5, dtype=wp.float32, device="cpu")
    assert gates.fail_mask is not None

    def no_alloc(*args, **kwargs):
        raise AssertionError("finalize_gate_sequence allocated a buffer")

    with monkeypatch.context() as m:
        m.setattr(wp, "empty", no_alloc)
        m.setattr(wp, "zeros", no_alloc)
        m.setattr(wp, "full", no_alloc)
        warp_gate.finalize_gate_sequence(gates, gate_width=0.5, gate_radius=0.0,
                                         min_gates=2, fallbacks=fallbacks,
                                         width_buf=width_buf)
    assert gates.fail_mask.numpy().tolist() == [0, 1]          # env 1: the count bit
    np.testing.assert_array_equal(gates.valid.numpy(), gates.fail_mask.numpy() == 0)


def test_finalize_gate_sequence_uses_canonical_dynamic_kernels_and_broadcasts_width():
    assert not hasattr(warp_gate, "_finalize_frame_k")
    assert not hasattr(warp_gate, "_finalize_validity_k")
    gates = _manual_sequence(E=2, G=4)
    pos = to_t(gates.position).view(2, 4, 3)
    tan = to_t(gates.tangent).view(2, 4, 3)
    for e in range(2):
        pos[e, 0] = torch.tensor([0.0, 0.0, 0.0])
        pos[e, 1] = torch.tensor([2.0, 0.0, 0.0])
        tan[e, :2] = torch.tensor([1.0, 0.0, 0.0])
    to_t(gates.count)[:] = torch.tensor([2, 2], dtype=torch.int32)
    # Default width_buf=None broadcasts scalar gate_width cleanly.
    warp_gate.finalize_gate_sequence(gates, gate_width=0.6, gate_radius=0.0, min_gates=2)
    hs = to_t(gates.half_size).view(2, 4)
    assert torch.allclose(hs[:, :2], torch.full((2, 2), 0.3))
    assert gates.valid.numpy().tolist() == [1, 1]


def test_finalize_gate_sequence_width_buf_none_never_calls_wp_full(monkeypatch):
    """width_buf=None must allocate via wp.empty + ops.fill on ctx.stream, never wp.full."""
    import warp as wp

    gates = _manual_sequence(E=2, G=4)
    pos = to_t(gates.position).view(2, 4, 3)
    tan = to_t(gates.tangent).view(2, 4, 3)
    for e in range(2):
        pos[e, 0] = torch.tensor([0.0, 0.0, 0.0])
        pos[e, 1] = torch.tensor([2.0, 0.0, 0.0])
        tan[e, :2] = torch.tensor([1.0, 0.0, 0.0])
    to_t(gates.count)[:] = torch.tensor([2, 2], dtype=torch.int32)

    def no_full(*args, **kwargs):
        raise AssertionError("wp.full uses current stream instead of ctx.stream")

    monkeypatch.setattr(wp, "full", no_full)
    warp_gate.finalize_gate_sequence(gates, gate_width=0.8, gate_radius=0.0, min_gates=2)
    hs = to_t(gates.half_size).view(2, 4)
    assert torch.allclose(hs[:, :2], torch.full((2, 2), 0.4))


def test_finalize_gate_sequence_explicit_width_buf_per_env_and_validation():
    """Explicit width_buf supplies per-env widths (superseding gate_width) and is validated."""
    import numpy as np
    import warp as wp

    gates = _manual_sequence(E=2, G=4)
    pos = to_t(gates.position).view(2, 4, 3)
    tan = to_t(gates.tangent).view(2, 4, 3)
    # Two gates separated by 0.2 in x with tangential bars along y: wide bar crosses if close?
    # Better: place two crossing bars in both envs (45 deg offset so half_size=0.5 crosses, 0.0 does not).
    for e in range(2):
        pos[e, 0] = torch.tensor([0.0, 0.0, 0.0])
        pos[e, 1] = torch.tensor([0.2, 0.2, 0.0])
        tan[e, 0] = torch.tensor([1.0, 0.0, 0.0])   # bar along y: x=0, y in [-hs, hs]
        tan[e, 1] = torch.tensor([0.0, 1.0, 0.0])   # bar along x: y=0.2, x in [0.2-hs, 0.2+hs]
    to_t(gates.count)[:] = torch.tensor([2, 2], dtype=torch.int32)

    # Env 0 has width 0.0 (no bar crossing); env 1 has width 1.0 (half_size=0.5, bars cross at (0, 0.2)).
    width_buf = wp.array(np.array([0.0, 1.0], dtype=np.float32), dtype=wp.float32, device="cpu")
    warp_gate.finalize_gate_sequence(
        gates, gate_width=0.0, gate_radius=0.0, min_gates=2, width_buf=width_buf
    )
    hs = to_t(gates.half_size).view(2, 4)
    assert torch.allclose(hs[0, :2], torch.zeros(2))
    assert torch.allclose(hs[1, :2], torch.full((2,), 0.5))
    assert gates.valid.numpy().tolist() == [1, 0]
    assert int(gates.fail_mask.numpy()[1]) & 16  # crossing bit

    # Invalid width_buf shape / dtype / type must raise.
    with pytest.raises(TypeError):
        warp_gate.finalize_gate_sequence(gates, width_buf=np.zeros(2, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        warp_gate.finalize_gate_sequence(gates, width_buf=wp.zeros(3, dtype=wp.float32, device="cpu"))
    with pytest.raises(ValueError, match="dtype"):
        warp_gate.finalize_gate_sequence(gates, width_buf=wp.zeros(2, dtype=wp.int32, device="cpu"))
