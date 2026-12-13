"""Sphere-vs-gate-shape collision (GateSDFChecker) tests."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from tests import _gate_shape_oracle as oracle
from track_gen._kernels.collision_gate_sdf import _gate_sdf_kernel
from track_gen.results import GateSequence, Layout
from track_gen.collision import GateContact, GateSDFChecker, GateShape, SquareFrame
from track_gen.ops import funcs

DEV = "cpu"
BIG = 1.0e30
GOLDEN = Path(__file__).resolve().parent / "goldens" / "frame_parity_0.3.npz"


# -- helpers --------------------------------------------------------------------------

def _rotate(q, v):
    """Rotate ``v [..., 3]`` by (x, y, z, w) quaternions ``q [..., 4]`` (float64)."""
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _rotate_inv(q, v):
    return _rotate(q * np.array([-1.0, -1.0, -1.0, 1.0]), v)


def _seq(pos, quat, hs, count, valid=None, **extra):
    """A ``GateSequence`` from ``[E, G, ...]`` gate arrays (other fields NaN/0)."""
    pos = np.asarray(pos, np.float32)
    E, G = pos.shape[:2]
    n = E * G
    nan3 = np.full((n, 3), np.nan, np.float32)
    valid = np.ones(E, np.int32) if valid is None else np.asarray(valid, np.int32)
    arr = {
        "position": wp.array(pos.reshape(n, 3), dtype=wp.vec3f, device=DEV),
        "orientation": wp.array(np.asarray(quat, np.float32).reshape(n, 4),
                                dtype=wp.quatf, device=DEV),
        "half_size": wp.array(np.asarray(hs, np.float32).reshape(n), device=DEV),
        "count": wp.array(np.asarray(count, np.int32), device=DEV),
        "valid": wp.array(valid, device=DEV),
    }
    for f in ("tangent", "forward", "left", "right"):
        arr[f] = wp.array(nan3, dtype=wp.vec3f, device=DEV)
    arr["generation"] = wp.zeros(E, dtype=wp.int32, device=DEV)
    arr["fail_mask"] = wp.array((1 - valid).astype(np.int32), device=DEV)
    arr.update(extra)
    return GateSequence(layout=Layout(E, G, DEV), **arr)


def _random_quats(rng, shape):
    q = rng.normal(size=shape + (4,))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _query(chk, positions, next_cp):
    pos = wp.array(np.asarray(positions, np.float32), dtype=wp.vec3f, device=DEV)
    nxt = wp.array(np.asarray(next_cp, np.int32), dtype=wp.int32, device=DEV)
    chk.bind_inputs(pos)
    chk.bind_window(nxt)
    c = chk.query()
    return {f: getattr(c, f).numpy().copy()
            for f in ("hit", "depth", "distance", "normal", "gate")}


def _window(next_cp, n, window):
    return [((next_cp - 1 + k) % n + n) % n for k in range(window)]


# -- parity with the frozen 0.3 FrameChecker ------------------------------------------

def test_parity_with_frozen_frame_checker():
    g = np.load(GOLDEN)
    E, G = int(g["num_envs"]), int(g["max_gates"])
    fields = ("position", "tangent", "forward", "orientation", "half_size", "left",
              "right", "valid", "count", "generation", "fail_mask")
    dtypes = {"position": wp.vec3f, "tangent": wp.vec3f, "forward": wp.vec3f,
              "left": wp.vec3f, "right": wp.vec3f, "orientation": wp.quatf}
    seq = GateSequence(layout=Layout(E, G, DEV), **{
        f: wp.array(g[f"gate_{f}"], dtype=dtypes.get(f, wp.dtype_from_numpy(g[f"gate_{f}"].dtype)),
                    device=DEV) for f in fields})
    shape = SquareFrame(float(g["frame_thickness"]), float(g["frame_depth"]))
    chk = GateSDFChecker(seq, E, shape, radius=float(g["radius"]))
    pos = wp.zeros(E, dtype=wp.vec3f, device=DEV)
    nxt = wp.zeros(E, dtype=wp.int32, device=DEV)
    chk.bind_inputs(pos)
    chk.bind_window(nxt)
    positions, next_cp, want = g["positions"], g["next_cp"], g["hit"]
    got = np.zeros_like(want)
    for s in range(want.shape[0]):
        nxt.assign(next_cp[s])
        for k in range(want.shape[1]):
            pos.assign(positions[s, k])
            got[s, k] = chk.query().hit.numpy()
    assert want.mean() >= 0.10
    np.testing.assert_array_equal(got, want)


# -- against the numpy oracle ---------------------------------------------------------

E_R, G_R = 8, 6
BORDER, DEPTH, R = 0.3, 0.05, 0.05


def _random_case(seed=0, samples=48):
    """Random far-apart gates and ``samples`` query sets near a random window gate."""
    rng = np.random.default_rng(seed)
    count = rng.integers(1, G_R + 1, E_R)
    pos = np.full((E_R, G_R, 3), np.nan)
    quat = np.full((E_R, G_R, 4), np.nan)
    hs = np.full((E_R, G_R), np.nan)
    for e in range(E_R):
        c = count[e]
        pos[e, :c] = np.arange(c)[:, None] * np.array([6.0, 0.0, 0.0]) \
            + rng.uniform(-1, 1, (c, 3))
        quat[e, :c] = _random_quats(rng, (c,))
        hs[e, :c] = rng.uniform(0.3, 0.6, c)
    next_cp = rng.integers(0, 8, (samples, E_R))
    pts = np.zeros((samples, E_R, 3))
    for s in range(samples):
        for e in range(E_R):
            gi = rng.choice(_window(next_cp[s, e], count[e], 4))
            local = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-1.1, 1.1),
                              rng.uniform(-1.1, 1.1)])
            pts[s, e] = pos[e, gi] + _rotate(quat[e, gi], local)
    return count, pos, quat, hs, next_cp, pts


def _oracle_min(count, pos, quat, hs, next_cp, p, window=4):
    """``(distance, gate)`` per env (float64 oracle)."""
    d = np.full(len(count), BIG)
    gate = np.full(len(count), -1)
    for e in range(len(count)):
        for gi in _window(next_cp[e], count[e], window):
            lp = _rotate_inv(quat[e, gi], p[e] - pos[e, gi])[None]
            v = oracle.square_frame_sdf(lp, hs[e, gi], BORDER, DEPTH)[0] - R
            if v < d[e]:
                d[e], gate[e] = v, gi
    return d, gate


def _checker(count, pos, quat, hs, shape=None, **kw):
    seq = _seq(pos, quat, hs, count)
    return GateSDFChecker(seq, E_R, shape or SquareFrame(BORDER, DEPTH), R, **kw)


def test_depth_distance_match_oracle():
    count, pos, quat, hs, next_cp, pts = _random_case(0)
    chk = _checker(count, pos, quat, hs)
    n_hit = 0
    for s in range(len(pts)):
        out = _query(chk, pts[s], next_cp[s])
        d, gate = _oracle_min(count, pos, quat, hs, next_cp[s], pts[s])
        np.testing.assert_allclose(out["distance"], d, atol=1e-5)
        np.testing.assert_array_equal(out["depth"], np.maximum(0.0, -out["distance"]))
        np.testing.assert_array_equal(out["hit"], (out["distance"] < 0).astype(np.int32))
        np.testing.assert_array_equal(out["gate"], gate)
        n_hit += int(out["hit"].sum())
    assert n_hit > 0.1 * pts.shape[0] * pts.shape[1]


def _oracle_grad(lp, hs, h=1e-6):
    g = np.zeros_like(lp)
    for a in range(3):
        dp = np.zeros(3)
        dp[a] = h
        g[:, a] = (oracle.square_frame_sdf(lp + dp, hs, BORDER, DEPTH)
                   - oracle.square_frame_sdf(lp - dp, hs, BORDER, DEPTH)) / (2 * h)
    return g


def test_normal_matches_oracle_gradient():
    count, pos, quat, hs, next_cp, pts = _random_case(1)
    chk = _checker(count, pos, quat, hs)
    checked = 0
    for s in range(len(pts)):
        out = _query(chk, pts[s], next_cp[s])
        smooth = np.zeros(E_R, bool)
        for e in range(E_R):
            gi = out["gate"][e]
            lp = _rotate_inv(quat[e, gi], pts[s, e] - pos[e, gi])
            g0 = _oracle_grad(lp[None], hs[e, gi])[0]
            # >= 1 cm from the medial surfaces: the gradient is the same 1 cm away.
            near = lp[None] + 0.01 * np.concatenate([np.eye(3), -np.eye(3)])
            if np.abs(_oracle_grad(near, hs[e, gi]) - g0).max() > 0.1:
                continue
            want = _rotate(quat[e, gi], g0)
            assert np.linalg.norm(out["normal"][e]) == pytest.approx(1.0, abs=1e-4)
            np.testing.assert_allclose(out["normal"][e], want, atol=1e-2)
            smooth[e] = True
            checked += 1
        # The push check only where the medial filter passed (no crease within 1 cm).
        after = _query(chk, pts[s] + 1e-3 * out["normal"], next_cp[s])
        assert (after["distance"][smooth] > out["distance"][smooth]).all()
    assert checked > 0.5 * pts.shape[0] * pts.shape[1]


# -- Review Focus 1-4 -----------------------------------------------------------------

def _one_gate_envs(E, hs=0.45, count=None, valid=None, G=3):
    pos = np.full((E, G, 3), np.nan)
    quat = np.full((E, G, 4), np.nan)
    hsa = np.full((E, G), np.nan)
    pos[:, 0] = 0.0
    quat[:, 0] = (0, 0, 0, 1)
    hsa[:, 0] = hs
    return _seq(pos, quat, hsa, np.ones(E) if count is None else count, valid)


def _assert_sentinel(out, envs):
    for e in envs:
        assert out["hit"][e] == 0 and out["depth"][e] == 0.0
        assert out["distance"][e] == np.float32(BIG)
        assert (out["normal"][e] == 0.0).all()
        assert out["gate"][e] == -1


def test_gate_sdf_sentinels():
    # env 0: valid + hit; 1: valid == 0; 2: count == 0; 3: NaN position;
    # 4: count == 3 but the window's other gates are NaN padding (gate 0 still found);
    # 5: count == 3, all three gates NaN.
    E = 6
    seq = _one_gate_envs(E, count=[1, 1, 0, 1, 3, 3], valid=[1, 0, 1, 1, 1, 1])
    pos = seq.position.numpy()
    pos[5 * 3] = np.nan
    seq.position.assign(pos)
    chk = GateSDFChecker(seq, E, SquareFrame(), radius=0.05)
    in_frame = [0.0, 0.6, 0.0]
    out = _query(chk, [in_frame] * E, np.zeros(E))
    assert out["hit"][0] == 1 and out["hit"][4] == 1 and out["gate"][4] == 0
    _assert_sentinel(out, [1, 2, 5])
    p = np.array([in_frame] * E)
    p[3] = np.nan
    out = _query(chk, p, np.zeros(E))
    _assert_sentinel(out, [1, 2, 3, 5])
    for f, v in out.items():
        assert not np.isnan(np.asarray(v, np.float64)).any(), f


def test_gate_sdf_normal_degenerate():
    # Centre of a frame member: on the medial planes of the ring and of the depth slab,
    # so the central differences cancel exactly.
    seq = _one_gate_envs(2)
    chk = GateSDFChecker(seq, 2, SquareFrame(0.3, 0.05), radius=0.05)
    out = _query(chk, [[0.0, 0.45 + 0.15, 0.0], [0.0, 0.0, -(0.45 + 0.15)]], [0, 0])
    assert (out["hit"] == 1).all()
    n = np.linalg.norm(out["normal"], axis=1)
    assert np.isfinite(out["normal"]).all()
    assert all(v == 0.0 or abs(v - 1.0) < 1e-4 for v in n)


def test_gate_sdf_per_gate_half_size():
    # Same local point (0, 0.5, 0): material of a hs=0.3 gate, opening of a hs=0.6 one.
    pos = np.zeros((2, 1, 3))
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (2, 1, 1))
    seq = _seq(pos, quat, [[0.3], [0.6]], [1, 1])
    chk = GateSDFChecker(seq, 2, SquareFrame(0.3, 0.05), radius=0.05)
    out = _query(chk, [[0.0, 0.5, 0.0]] * 2, [0, 0])
    np.testing.assert_array_equal(out["hit"], [1, 0])
    # hs=0.3: inside the border, 2.5 cm from the depth faces; hs=0.6: 0.1 into the opening.
    np.testing.assert_allclose(out["distance"], [-0.025 - 0.05, 0.1 - 0.05], atol=1e-6)


def test_gate_sdf_window_wraps():
    # 3 gates, window 4: the window from next_cp=0 is (2, 0, 1, 2).
    E, G = 2, 3
    rng = np.random.default_rng(3)
    pos = np.zeros((E, G, 3))
    pos[:, :, 0] = np.arange(G) * 5.0
    quat = np.tile(_random_quats(rng, (G,)), (E, 1, 1))
    hs = np.full((E, G), 0.45)
    seq = _seq(pos, quat, hs, [G, G])
    chk = GateSDFChecker(seq, E, SquareFrame(), radius=0.05, window=4)
    for next_cp in (0, 1, 2, 5, -1):
        for target in range(G):
            p = pos[:, target] + _rotate(quat[:, target], np.array([0.0, 0.6, 0.1]))
            out = _query(chk, p, [next_cp] * E)
            assert ((out["gate"] >= 0) & (out["gate"] < G)).all()
            np.testing.assert_array_equal(out["gate"], [target] * E)
            d = oracle.square_frame_sdf(np.array([[0.0, 0.6, 0.1]]), 0.45, 0.3, 0.05)
            np.testing.assert_allclose(out["distance"], d[0] - 0.05, atol=1e-5)


# -- custom shapes, the kernel cache, validation --------------------------------------

@wp.func
def _tall_sdf(p: wp.vec3f, hs: float, prm: wp.vec4f) -> float:
    b = prm[0]
    ring = funcs.op_subtract(funcs.sd_box2(p[1], p[2], hs + b, 2.0 * hs + b),
                             funcs.sd_box2(p[1], p[2], hs, 2.0 * hs))
    return funcs.sd_extrude(ring, p[0], 0.5 * prm[1])


@wp.func
def _tall_opening(y: float, z: float, hs: float, prm: wp.vec4f) -> float:
    return funcs.sd_box2(y, z, hs, 2.0 * hs)


@dataclass(frozen=True)
class TallFrame(GateShape):
    """A frame around an ``hs`` x ``2 hs`` (half-extents) rectangular opening."""

    border: float = 0.3
    depth: float = 0.05
    sdf = _tall_sdf
    opening = _tall_opening

    def params(self):
        return (self.border, self.depth)


def test_custom_shape_and_kernel_cache():
    hs = 0.45
    seq = _one_gate_envs(1, hs=hs)
    p = [[0.0, 0.0, 1.5 * hs]]
    tall = GateSDFChecker(seq, 1, TallFrame(), radius=0.05)
    sq = GateSDFChecker(seq, 1, SquareFrame(), radius=0.05)
    sq2 = GateSDFChecker(seq, 1, SquareFrame(border=0.2), radius=0.05)
    out_t = _query(tall, p, [0])
    assert out_t["hit"][0] == 0
    assert out_t["distance"][0] == pytest.approx(0.5 * hs - 0.05, abs=1e-6)
    assert _query(sq, p, [0])["hit"][0] == 1
    k = _gate_sdf_kernel(SquareFrame.sdf)
    assert sq._kernel is k and sq2._kernel is k
    assert _gate_sdf_kernel(TallFrame.sdf) is tall._kernel
    assert tall._kernel is not k
    assert tall.shape == TallFrame() and sq2.shape == SquareFrame(border=0.2)
    assert isinstance(tall.result, GateContact)
    snap = tall.result.clone()
    assert snap.distance is not tall.result.distance
    np.testing.assert_array_equal(snap.distance.numpy(), tall.result.distance.numpy())


def test_validation_errors():
    seq = _one_gate_envs(2)
    for kw in (dict(radius=0.0), dict(radius=-1.0), dict(radius=0.05, window=0)):
        with pytest.raises(ValueError, match="GateSDFChecker"):
            GateSDFChecker(seq, 2, SquareFrame(), **kw)
    with pytest.raises(ValueError, match="GateSDFChecker: num_envs=3"):
        GateSDFChecker(seq, 3, SquareFrame(), radius=0.05)
    with pytest.raises(ValueError, match="GateSDFChecker: invalid SquareFrame.*border"):
        GateSDFChecker(seq, 2, SquareFrame(border=-0.1), radius=0.05)
    with pytest.raises(TypeError, match="GateSDFChecker: shape must be a GateShape"):
        GateSDFChecker(seq, 2, object(), radius=0.05)

    class NoSdf(GateShape):
        pass

    with pytest.raises(TypeError, match="GateSDFChecker: NoSdf.sdf must be a @wp.func"):
        GateSDFChecker(seq, 2, NoSdf(), radius=0.05)
    chk = GateSDFChecker(seq, 2, SquareFrame(), radius=0.05)
    with pytest.raises(RuntimeError, match="bind_inputs"):
        chk.query()
