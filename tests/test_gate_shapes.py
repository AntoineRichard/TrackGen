"""SDF building blocks and the built-in gate shapes."""
import numpy as np
import pytest
import warp as wp

from track_gen._kernels.gate_shapes import GateShape, RoundFrame, SquareFrame
from track_gen.ops import funcs
from tests import _gate_shape_oracle as oracle


def _make_kernel(fn):
    @wp.kernel
    def k(p: wp.array(dtype=wp.vec3f), hs: float, prm: wp.vec4f,
          out: wp.array(dtype=wp.float32)):
        i = wp.tid()
        out[i] = fn(p[i], hs, prm)
    return k


def _run(shape, pts, hs=0.45):
    pts = np.asarray(pts, np.float32).reshape(-1, 3)
    p = wp.array(pts, dtype=wp.vec3f, device="cpu")
    out = wp.zeros(len(pts), dtype=wp.float32, device="cpu")
    wp.launch(_make_kernel(shape.sdf), dim=len(pts),
              inputs=[p, hs, shape.packed(), out], device="cpu")
    return out.numpy()


def _pts(n=4096):
    return np.random.default_rng(0).uniform(-1.2, 1.2, (n, 3)).astype(np.float32)


def test_square_sdf_matches_oracle():
    p = _pts()
    np.testing.assert_allclose(_run(SquareFrame(), p),
                               oracle.square_frame_sdf(p, 0.45, 0.3, 0.05), atol=1e-5)


def test_round_sdf_matches_oracle():
    p = _pts()
    np.testing.assert_allclose(_run(RoundFrame(), p),
                               oracle.round_frame_sdf(p, 0.45, 0.3, 0.05), atol=1e-5)


def test_square_sdf_known_points():
    d = _run(SquareFrame(), [(0, 0, 0), (0, 0.6, 0), (0, 0.75, 0), (0.025, 0.6, 0)])
    assert d[0] == pytest.approx(0.45, abs=1e-6)
    assert d[1] < 0
    assert d[2] == pytest.approx(0.0, abs=1e-6)
    assert d[3] == pytest.approx(0.0, abs=1e-6)


def test_openings():
    prm = SquareFrame().packed()
    assert SquareFrame.opening(0.44, 0.44, 0.45, prm) < 0
    assert RoundFrame.opening(0.44, 0.44, 0.45, prm) > 0
    assert RoundFrame.opening(0.3, 0.0, 0.45, prm) < 0


def test_shape_validate_and_padding():
    with pytest.raises(ValueError):
        SquareFrame(border=-0.1).validate()
    with pytest.raises(ValueError):
        SquareFrame(depth=0.0).validate()
    SquareFrame().validate()

    class Five(GateShape):
        def params(self):
            return (1.0,) * 5

    class One(GateShape):
        def params(self):
            return (2.5,)

    with pytest.raises(ValueError):
        Five().packed()
    assert tuple(One().packed()) == (2.5, 0.0, 0.0, 0.0)
    assert SquareFrame().params() == (0.3, 0.05)
    assert RoundFrame(border=0.2, depth=0.1).params() == (0.2, 0.1)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_packed_rejects_non_finite(bad):
    class Custom(GateShape):
        def params(self):
            return (0.3, bad)

    with pytest.raises(ValueError, match="finite"):
        Custom().packed()
    # validate() accepts an infinite border (inf > 0); packed() still rejects it.
    if bad > 0:
        SquareFrame(border=bad).validate()
    with pytest.raises(ValueError, match="finite"):
        SquareFrame(border=bad).packed()


def test_ops_funcs_exported():
    for name in ("sd_box", "sd_box2", "sd_circle", "sd_extrude", "op_union",
                 "op_subtract", "op_intersect"):
        assert name in funcs.__all__
        assert hasattr(funcs, name)
