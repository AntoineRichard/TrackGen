"""End-to-end tests for the 3D gate pipeline: Z profile wiring, gate_align
frame modes, and grade validity (Task 4)."""
import numpy as np
import pytest
import warp as wp

from track_gen import GateGenerator, PerEnvSeededRNG, presets

E = 8


def _gen(**kw):
    spec = presets.gates(device="cpu", num_envs=E, gate_width=0.05, **kw)
    rng = PerEnvSeededRNG(seeds=42, num_envs=E, device="cpu")
    g = GateGenerator(spec, rng)
    return g, g.generate(), spec


def _valid_gates(seq, spec, e):
    n = int(seq.count.numpy()[e])
    G = int(spec.batch.max_gates)
    sl = slice(e * G, e * G + n)
    return (seq.position.numpy()[sl], seq.tangent.numpy()[sl],
            seq.orientation.numpy()[sl], seq.left.numpy()[sl],
            seq.right.numpy()[sl])


def test_z_profile_reaches_positions():
    _, seq, spec = _gen(elevation=("uniform", {"z_min": 1.0, "z_max": 2.0}))
    valid = seq.valid.numpy()
    assert valid.any()
    for e in np.flatnonzero(valid):
        p, _, _, _, _ = _valid_gates(seq, spec, e)
        assert (p[:, 2] >= 1.0 - 1e-5).all() and (p[:, 2] <= 2.0 + 1e-5).all()
        assert p[:, 2].std() > 0.0


def test_yaw_only_gates_stay_upright():
    _, seq, spec = _gen(elevation=("uniform", {"z_min": 0.5, "z_max": 3.0}),
                        gate_align="yaw_only")
    for e in np.flatnonzero(seq.valid.numpy()):
        p, _, _, l, r = _valid_gates(seq, spec, e)
        # posts horizontal: left/right at the same altitude as the center
        np.testing.assert_allclose(l[:, 2], p[:, 2], atol=1e-5)
        np.testing.assert_allclose(r[:, 2], p[:, 2], atol=1e-5)


def test_full_tangent_follows_slope():
    _, seq, spec = _gen(
        elevation=("random_walk", {"z_base": 1.5, "z_min": 0.5, "z_max": 3.0,
                                   "z_max_step": 0.5}),
        gate_align="full_tangent",
    )
    saw_tilt = False
    for e in np.flatnonzero(seq.valid.numpy()):
        p, t, q, _, _ = _valid_gates(seq, spec, e)
        # orientation x-axis == unit tangent (full alignment)
        for i in range(len(p)):
            x, y, z, w = q[i]
            fwd = np.array([
                1 - 2 * (y * y + z * z),
                2 * (x * y + w * z),
                2 * (x * z - w * y)])
            np.testing.assert_allclose(fwd, t[i], atol=1e-4)
            if abs(t[i][2]) > 1e-3:
                saw_tilt = True
    assert saw_tilt


def test_grade_validity_flags_steep_uniform():
    _, seq_off, _ = _gen(elevation=("uniform", {"z_min": 0.0, "z_max": 50.0}))
    _, seq_on, _ = _gen(elevation=("uniform", {"z_min": 0.0, "z_max": 50.0}),
                        z_valid_grade=0.5)
    # absurd z range: with the check on, strictly fewer (realistically zero)
    # envs stay valid
    assert seq_on.valid.numpy().sum() < max(1, seq_off.valid.numpy().sum())


def _run_validity(positions, tangents, cnt, grade, gate_width=0.0,
                  center_distance=0.05, min_gates=4):
    """Launch _finalize_validity_bars_k on a hand-built single-env course and
    return the resulting valid flag. Fields other than position/tangent are
    filled with valid (finite, non-crossing) placeholders so only the grade
    check can flip validity."""
    from track_gen._kernels import warp_gate

    wp.init()
    G = positions.shape[0]
    pos = wp.array(positions.astype(np.float32), dtype=wp.vec3f, device="cpu")
    tan = wp.array(tangents.astype(np.float32), dtype=wp.vec3f, device="cpu")
    # forward placeholder: finite, non-degenerate, so only the grade check can
    # flip validity (mirror the tangent components).
    fwd = wp.array(tangents.astype(np.float32), dtype=wp.vec3f, device="cpu")
    ident = np.tile(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (G, 1))
    orient = wp.array(ident, dtype=wp.quatf, device="cpu")
    half = wp.full(G, 0.5 * float(gate_width), dtype=wp.float32, device="cpu")
    # posts coincide with centers (gate_width 0) => no crossings
    left = wp.array(positions.astype(np.float32), dtype=wp.vec3f, device="cpu")
    right = wp.array(positions.astype(np.float32), dtype=wp.vec3f, device="cpu")
    count = wp.array(np.array([cnt], np.int32), dtype=wp.int32, device="cpu")
    valid = wp.zeros(1, dtype=wp.int32, device="cpu")
    wp.launch(
        warp_gate._finalize_validity_bars_k,
        dim=1,
        inputs=[pos, tan, fwd, orient, half, left, right, count, G,
                int(min_gates), float(center_distance),
                float(grade), valid, wp.zeros(1, dtype=wp.int32, device="cpu")],
        device="cpu",
    )
    return int(valid.numpy()[0])


def test_grade_validity_flags_closing_chord():
    # Footgun 3: the grade check wraps around (j = (i+1) % cnt). Build a course
    # that is FLAT on the first two open chords but steep across both the
    # closing chord (gate 3 -> gate 0) and the interior chord 2 -> 3.
    # NOTE: this does NOT isolate the closing chord on its own -- chord 2->3
    # is EQUALLY steep (dxy=1, dz=5 => grade 5.0, same as the closing chord
    # 3->0: dxy=1, dz=5 => grade 5.0) so a mutant kernel that dropped the
    # wraparound (j = i+1 instead of (i+1) % cnt, skipping the closing chord
    # entirely) would still flag this env via chord 2->3 alone, and this test
    # would pass vacuously. It only demonstrates the check fires somewhere on
    # this geometry; see test_grade_validity_flags_closing_chord_isolated
    # below for a geometry where only the closing chord can flip validity.
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    zs = np.array([0.0, 0.0, 0.0, 5.0])  # closing chord p3->p0: dz=5 over ds=1
    positions = np.column_stack([xy, zs])
    # non-degenerate 3D tangents (full norm > 0) so the tangent-length check
    # passes regardless of the grade check
    tangents = np.tile(np.array([1.0, 0.0, 0.0]), (4, 1))
    assert _run_validity(positions, tangents, cnt=4, grade=0.0) == 1
    assert _run_validity(positions, tangents, cnt=4, grade=1.0) == 0


def test_grade_validity_flags_closing_chord_isolated():
    # True isolation of the closing chord (gate 3 -> gate 0), unlike the test
    # above: long interior chords keep every open-chord grade small while the
    # closing chord is short and steep, so it alone can flip validity.
    #
    # gates: p0=(0,0,0), p1=(10,0,0), p2=(10,1,0), p3=(0,1,5)
    #   chord 0->1: dxy=10, dz=|0-0|=0   -> grade 0/10   = 0.0
    #   chord 1->2: dxy=1,  dz=|0-0|=0   -> grade 0/1    = 0.0
    #   chord 2->3: dxy=sqrt((0-10)^2+(1-1)^2)=10, dz=|5-0|=5 -> grade 5/10 = 0.5
    #   chord 3->0 (closing, wraparound): dxy=sqrt((0-0)^2+(0-1)^2)=1,
    #                                     dz=|0-5|=5 -> grade 5/1 = 5.0
    #
    # So the closing chord (grade 5.0) is far steeper than every open chord
    # (max 0.5). With z_valid_grade=1.0, only the closing chord's grade
    # (5.0 > 1.0) violates -> invalid. With the check disabled (0.0) or with
    # a threshold above the closing chord's grade (6.0 > 5.0), nothing
    # violates -> valid.
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 1.0], [0.0, 1.0]])
    zs = np.array([0.0, 0.0, 0.0, 5.0])
    positions = np.column_stack([xy, zs])
    tangents = np.tile(np.array([1.0, 0.0, 0.0]), (4, 1))
    assert _run_validity(positions, tangents, cnt=4, grade=1.0) == 0
    assert _run_validity(positions, tangents, cnt=4, grade=0.0) == 1
    assert _run_validity(positions, tangents, cnt=4, grade=6.0) == 1


def test_grade_validity_open_chord_still_flagged():
    # Control: a steep OPEN chord (p1->p2) is flagged too, confirming the loop
    # covers interior chords, not only the closing one.
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    zs = np.array([0.0, 0.0, 5.0, 5.0])  # open chord p1->p2: dz=5 over ds=1
    positions = np.column_stack([xy, zs])
    tangents = np.tile(np.array([1.0, 0.0, 0.0]), (4, 1))
    assert _run_validity(positions, tangents, cnt=4, grade=0.0) == 1
    assert _run_validity(positions, tangents, cnt=4, grade=1.0) == 0


def test_near_vertical_tangent_stays_valid():
    # Footgun 1: full_tangent on a steep segment yields a near-vertical 3D
    # tangent whose XY norm is tiny. The tangent-length validity check must use
    # the full 3D norm, or such a gate is wrongly flagged invalid.
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    zs = np.array([0.0, 1.0, 1.0, 0.0])
    positions = np.column_stack([xy, zs])
    # gate 0 has an almost purely vertical tangent (tiny XY component): its 3D
    # norm is ~1 but its XY norm is 1e-7, so an XY-only length check would
    # flag it. Other gates have plain horizontal tangents.
    tangents = np.array([
        [1e-7, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    # grade off: geometry is otherwise valid; the near-vertical tangent must
    # not by itself invalidate the env.
    assert _run_validity(positions, tangents, cnt=4, grade=0.0) == 1


def test_flat_default_matches_2d_goldens():
    # z_profile default is "flat" with z_base 0: Task 1 goldens still hold
    # (also covered by test_golden_migration, asserted here for locality).
    _, seq, cfg = _gen()
    for e in np.flatnonzero(seq.valid.numpy()):
        p, _, _, _, _ = _valid_gates(seq, cfg, e)
        np.testing.assert_allclose(p[:, 2], 0.0, atol=0.0)


def test_frame_fallback_counter_increments_on_near_vertical():
    """A near-vertical full_tangent gate must engage the +x fallback and
    count it; a planar gate in the same launch must not."""
    from track_gen._kernels import warp_gate
    from track_gen._kernels.collision_geom import _safe_normalize3  # noqa: F401 (kernel dep)

    wp.init()
    E1, G1 = 1, 2
    dev = "cpu"
    nan3 = np.full(3, np.nan, np.float32)
    pos = wp.array(np.array([[0, 0, 0], [1, 0, 0]], np.float32), dtype=wp.vec3f, device=dev)
    # gate 0 tangent is (numerically) vertical; gate 1 planar
    tan = wp.array(np.array([[1e-8, 0, 1], [1, 0, 0]], np.float32), dtype=wp.vec3f, device=dev)
    forward = wp.array(np.tile(nan3, (G1, 1)), dtype=wp.vec3f, device=dev)
    quat = wp.array(np.tile(np.full(4, np.nan, np.float32), (G1, 1)), dtype=wp.quatf, device=dev)
    hs = wp.zeros(G1, dtype=wp.float32, device=dev)
    left = wp.array(np.tile(nan3, (G1, 1)), dtype=wp.vec3f, device=dev)
    right = wp.array(np.tile(nan3, (G1, 1)), dtype=wp.vec3f, device=dev)
    count = wp.array(np.array([2], np.int32), dtype=wp.int32, device=dev)
    fallbacks = wp.zeros(E1, dtype=wp.int32, device=dev)
    width_buf = wp.full(E1, 0.1, dtype=wp.float32, device=dev)
    wp.launch(warp_gate._finalize_frame_dyn_k, dim=E1 * G1,
              inputs=[pos, tan, forward, quat, hs, left, right, count, G1,
                      width_buf, 1, fallbacks, pos, tan], device=dev)
    assert int(fallbacks.numpy()[0]) == 1  # exactly the vertical gate
    fwd0 = forward.numpy()[0]
    np.testing.assert_allclose(fwd0, [1.0, 0.0, 0.0], atol=1e-6)  # +x fallback


def test_frame_fallback_counter_zero_on_planar_generation():
    # A full end-to-end planar generation (default flat z_profile) never
    # produces a near-vertical tangent, so the fallback must never engage.
    g, _, _ = _gen(gate_align="full_tangent")
    assert int(g.frame_fallbacks.numpy().sum()) == 0
