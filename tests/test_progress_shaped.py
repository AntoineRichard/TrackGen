"""Shape-aware gate pass detection (``ProgressTracker(..., shape=)``)."""
from dataclasses import dataclass

import numpy as np
import pytest
import warp as wp

from track_gen._src import progress as prog_mod
from track_gen._src.checkpoints import CheckpointSet
from track_gen._src.progress import _shaped_progress_kernel
from track_gen._src.types import GateSequence, Layout
from track_gen.collision import GateSDFChecker, GateShape, RoundFrame, SquareFrame
from track_gen.ops import funcs
from track_gen.progress import ProgressTracker
from track_gen.testing import trace_launches

DEV = "cpu"
FIELDS = ("passed", "checkpoint_passed", "next_checkpoint", "laps", "progress",
          "wrong_way", "wrong_checkpoint", "dist_to_next")


def _seq(centers, hs):
    """Gates facing +x at ``centers [E, G, 3]`` with half-sizes ``hs [E, G]``.

    Gate-local frame: y = left = +y world, z = up = +z world (u runs left -> right,
    so u = -y)."""
    centers = np.asarray(centers, np.float32)
    hs = np.asarray(hs, np.float32)
    E, G = centers.shape[:2]
    n = E * G
    off = np.zeros((E, G, 3), np.float32)
    off[..., 1] = hs
    fwd = np.tile(np.array([1.0, 0.0, 0.0], np.float32), (n, 1))
    quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (n, 1))

    def v3(a):
        return wp.array(np.asarray(a, np.float32).reshape(n, 3), dtype=wp.vec3f,
                        device=DEV)

    return GateSequence(
        layout=Layout(E, G, DEV), position=v3(centers), tangent=v3(fwd),
        forward=v3(fwd), orientation=wp.array(quat, dtype=wp.quatf, device=DEV),
        half_size=wp.array(hs.reshape(n), device=DEV), left=v3(centers + off),
        right=v3(centers - off), valid=wp.ones(E, dtype=wp.int32, device=DEV),
        count=wp.full(E, G, dtype=wp.int32, device=DEV),
        generation=wp.zeros(E, dtype=wp.int32, device=DEV),
        fail_mask=wp.zeros(E, dtype=wp.int32, device=DEV))


def _one_gate_ahead(E=1, hs=0.45):
    """Gate 0 (the target) at (0, 0, 1), gate 1 far ahead at (5, 0, 1); gate_width=0.9."""
    hs = np.broadcast_to(np.asarray(hs, np.float32), (E,))
    centers = np.zeros((E, 2, 3), np.float32)
    centers[:, 0] = (0.0, 0.0, 1.0)
    centers[:, 1] = (5.0, 0.0, 1.0)
    return CheckpointSet.from_gates(_seq(centers, np.stack([hs, hs], axis=1)))


def _vec3(a):
    return wp.array(np.asarray(a, np.float32).reshape(-1, 3), dtype=wp.vec3f, device=DEV)


def _run(cps, path, shape):
    """Feed ``path [S, E, 3]`` to a tracker; returns the last events as numpy."""
    tr = ProgressTracker(cps, shape=shape)
    for p in path:
        ev = tr.update(_vec3(p))
    return {f: getattr(ev, f).numpy().copy() for f in FIELDS}


def _segment(y, z, forward=True):
    """A straight segment through gate 0's plane at local (y, z)."""
    a, b = [-0.2, y, 1.0 + z], [0.2, y, 1.0 + z]
    return [[a], [b]] if forward else [[b], [a]]


def test_round_corner_is_not_a_pass():
    cps = _one_gate_ahead()
    path = _segment(0.40, 0.40)
    ev = _run(cps, path, RoundFrame())
    assert ev["passed"][0] == 0 and ev["wrong_checkpoint"][0] == -1
    assert ev["next_checkpoint"][0] == 0
    for shape in (None, SquareFrame()):
        ev = _run(cps, path, shape)
        assert ev["passed"][0] == 1 and ev["checkpoint_passed"][0] == 0


def test_round_inside_disc_is_a_pass():
    ev = _run(_one_gate_ahead(), _segment(0.30, 0.0), RoundFrame())
    assert ev["passed"][0] == 1 and ev["next_checkpoint"][0] == 1


def test_wrong_way_follows_opening():
    cps = _one_gate_ahead()
    path = _segment(0.40, 0.40, forward=False)
    assert _run(cps, path, RoundFrame())["wrong_way"][0] == 0
    assert _run(cps, path, None)["wrong_way"][0] == 1
    assert _run(_one_gate_ahead(), _segment(0.30, 0.0, forward=False),
                RoundFrame())["wrong_way"][0] == 1


def test_wrong_checkpoint_scan_follows_opening():
    """The non-target scan uses the same opening test as the target."""
    cps = _one_gate_ahead()
    corner = [[[4.8, 0.40, 1.40]], [[5.2, 0.40, 1.40]]]       # gate 1's round corner
    inside = [[[4.8, 0.30, 1.0]], [[5.2, 0.30, 1.0]]]
    assert _run(cps, corner, RoundFrame())["wrong_checkpoint"][0] == -1
    assert _run(cps, corner, None)["wrong_checkpoint"][0] == 1
    assert _run(cps, inside, RoundFrame())["wrong_checkpoint"][0] == 1


def test_square_shape_equals_shapeless():
    rng = np.random.default_rng(7)
    E, G, S = 200, 3, 40
    hs = rng.uniform(0.25, 0.6, (E, G))
    centers = np.zeros((E, G, 3))
    centers[..., 0] = np.arange(G) * 2.0
    centers[..., 2] = 1.0
    centers[..., 1:] += rng.uniform(-0.2, 0.2, (E, G, 2))
    cps = CheckpointSet.from_gates(_seq(centers, hs))
    # Random walks: mostly forward along x, with lateral/vertical wander and some
    # backward steps, so passes, misses, wrong-way and wrong-checkpoint events occur.
    start = np.stack([np.full(E, -0.5), rng.uniform(-0.6, 0.6, E),
                      1.0 + rng.uniform(-0.6, 0.6, E)], axis=1)
    steps = np.concatenate([rng.uniform(-0.15, 0.4, (S, E, 1)),
                            rng.normal(0.0, 0.12, (S, E, 2))], axis=2)
    path = (start[None] + np.cumsum(steps, axis=0)).astype(np.float32)
    trs = [ProgressTracker(cps, shape=SquareFrame()), ProgressTracker(cps)]
    seen = {"passed": 0, "incomplete": 0, "wrong_way": 0, "wrong_checkpoint": 0}
    for s in range(S):
        pos = _vec3(path[s])
        a, b = (t.update(pos) for t in trs)
        for f in FIELDS:
            np.testing.assert_array_equal(getattr(a, f).numpy(), getattr(b, f).numpy(),
                                          err_msg=f"{f} at step {s}")
        seen["passed"] += int(b.passed.numpy().sum())
        seen["wrong_way"] += int(b.wrong_way.numpy().sum())
        seen["wrong_checkpoint"] += int((b.wrong_checkpoint.numpy() >= 0).sum())
    seen["incomplete"] = int((trs[1].result.progress.numpy() < G).sum())
    assert all(v > 0 for v in seen.values()), seen


def test_shaped_pass_per_gate_half_size():
    """Review Focus 3: the opening follows each gate's own half-size."""
    cps = _one_gate_ahead(E=2, hs=[0.3, 0.6])
    path = [[[-0.2, 0.0, 1.45], [-0.2, 0.0, 1.45]], [[0.2, 0.0, 1.45], [0.2, 0.0, 1.45]]]
    for shape in (RoundFrame(), SquareFrame()):
        ev = _run(cps, path, shape)
        np.testing.assert_array_equal(ev["passed"], [0, 1])
    # Off-axis: inside the square of hs=0.6 but outside its disc.
    path = [[[-0.2, 0.5, 1.5]] * 2, [[0.2, 0.5, 1.5]] * 2]
    np.testing.assert_array_equal(_run(cps, path, RoundFrame())["passed"], [0, 0])
    np.testing.assert_array_equal(_run(cps, path, SquareFrame())["passed"], [0, 1])


def test_shapeless_kernel_unchanged():
    assert prog_mod._progress_update_k.key == "_progress_update_k"
    cps = _one_gate_ahead()
    tr = ProgressTracker(cps)
    assert tr.shape is None
    pos = _vec3([[0.0, 0.0, 0.0]])
    with trace_launches() as tr_none:
        tr.update(pos)
    assert tr_none.kernels() == ["track_gen._src.progress._progress_update_k"]
    assert len(tr_none.records[0].arrays) + len(tr_none.records[0].scalars) == 25
    shaped = ProgressTracker(cps, shape=RoundFrame())
    assert shaped.shape == RoundFrame()
    with trace_launches() as tr_shape:
        shaped.update(pos)
    assert len(tr_shape.kernels()) == 1
    assert tr_shape.kernels() != tr_none.kernels()


def test_shaped_kernel_cached_per_opening():
    assert _shaped_progress_kernel(SquareFrame.opening) \
        is _shaped_progress_kernel(SquareFrame.opening)
    assert _shaped_progress_kernel(RoundFrame.opening) \
        is not _shaped_progress_kernel(SquareFrame.opening)
    a = ProgressTracker(_one_gate_ahead(), shape=SquareFrame(border=0.1))
    b = ProgressTracker(_one_gate_ahead(), shape=SquareFrame(border=0.5))
    assert a._kernel is b._kernel


def test_shape_validation():
    cps = _one_gate_ahead()
    with pytest.raises(TypeError, match="GateShape"):
        ProgressTracker(cps, shape="round")

    class NoOpening(GateShape):
        sdf = SquareFrame.sdf

    with pytest.raises(TypeError, match="opening"):
        ProgressTracker(cps, shape=NoOpening())
    with pytest.raises(ValueError, match="RoundFrame"):
        ProgressTracker(cps, shape=RoundFrame(border=-0.1))


def test_shaped_dist_and_reset_match_shapeless_layout():
    """dist_to_next and reset behave as in the shape-less tracker."""
    cps = _one_gate_ahead()
    tr = ProgressTracker(cps, shape=RoundFrame())
    tr.update(_vec3([[-0.2, 0.0, 1.0]]))
    ev = tr.update(_vec3([[0.2, 0.0, 1.0]]))
    assert ev.passed.numpy()[0] == 1
    np.testing.assert_allclose(ev.dist_to_next.numpy(), [4.8], rtol=1e-6)
    tr.reset(wp.ones(1, dtype=wp.int32, device=DEV))
    ev = tr.update(_vec3([[0.2, 0.0, 1.0]]))
    assert ev.next_checkpoint.numpy()[0] == 0 and ev.passed.numpy()[0] == 0


# -- the opening mapping (y = -u, z = v) on posed gates ------------------------------

@wp.func
def _ul_opening(y: float, z: float, hs: float, prm: wp.vec4f) -> float:
    # Open only for 0 <= y <= hs (left) and 0 <= z <= hs / 2 (upper): asymmetric in
    # y, in z, and under the y <-> z swap.
    return funcs.sd_box2(y - 0.5 * hs, z - 0.25 * hs, 0.5 * hs, 0.25 * hs)


@wp.func
def _ul_sdf(p: wp.vec3f, hs: float, prm: wp.vec4f) -> float:
    plate = funcs.sd_box2(p[1], p[2], hs + prm[0], hs + prm[0])
    return funcs.sd_extrude(funcs.op_subtract(plate, _ul_opening(p[1], p[2], hs, prm)),
                            p[0], 0.5 * prm[1])


@dataclass(frozen=True)
class UpperLeftWindow(GateShape):
    """A plate whose only opening is a window in the upper-left of the gate square."""

    border: float = 0.3
    depth: float = 0.05
    sdf = _ul_sdf
    opening = _ul_opening

    def params(self):
        return (self.border, self.depth)


def _rot(q, v):
    """Rotate ``v [..., 3]`` by (x, y, z, w) quaternions ``q [..., 4]``."""
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _qmul(a, b):
    (ax, ay, az, aw), (bx, by, bz, bw) = a, b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


_S = np.sqrt(0.5)
_YAW90 = np.array([0.0, 0.0, _S, _S])                       # forward = +y world
_POSES = np.stack([
    _YAW90,
    _qmul(_YAW90, np.array([_S, 0.0, 0.0, _S])),            # + roll 90 about forward
    np.array([0.3, -0.5, 0.4, 0.7]) / np.linalg.norm([0.3, -0.5, 0.4, 0.7]),
])


def _posed_seq(hs=0.45):
    """One env per pose in ``_POSES``: gate 0 at (1, 2, 3), gate 1 5 m ahead of it;
    ``left``/``right``/``forward`` consistent with each gate's orientation."""
    E, G = len(_POSES), 2
    q = np.repeat(_POSES[:, None], G, axis=1)
    fwd = _rot(q, np.array([1.0, 0.0, 0.0]))
    lat = hs * _rot(q, np.array([0.0, 1.0, 0.0]))
    centers = np.array([1.0, 2.0, 3.0]) + np.arange(G)[None, :, None] * 5.0 * fwd
    n = E * G

    def v3(a):
        return wp.array(np.asarray(a, np.float32).reshape(n, 3), dtype=wp.vec3f,
                        device=DEV)

    return GateSequence(
        layout=Layout(E, G, DEV), position=v3(centers), tangent=v3(fwd),
        forward=v3(fwd), orientation=wp.array(q.reshape(n, 4).astype(np.float32),
                                              dtype=wp.quatf, device=DEV),
        half_size=wp.full(n, hs, dtype=wp.float32, device=DEV),
        left=v3(centers + lat), right=v3(centers - lat),
        valid=wp.ones(E, dtype=wp.int32, device=DEV),
        count=wp.full(E, G, dtype=wp.int32, device=DEV),
        generation=wp.zeros(E, dtype=wp.int32, device=DEV),
        fail_mask=wp.zeros(E, dtype=wp.int32, device=DEV))


@pytest.mark.parametrize("yz, opening_side", [
    ((0.3, 0.1), True),        # (a) upper-left window: a pass, no contact
    ((-0.3, 0.1), False),      # (b) the right mirror is solid: a contact, no pass
    ((0.3, -0.1), False),      # (c) below the window (lower-left): no pass
])
def test_shaped_pass_mapping_on_posed_gates(yz, opening_side):
    """Gate-local (y, z) maps to the opening's (y, z) on yawed, rolled and generally
    posed gates; ProgressTracker and GateSDFChecker agree at the same points. Point
    (a) fails under a y flip, a z flip or a y <-> z swap of the mapping."""
    seq = _posed_seq()
    E = seq.layout.num_envs
    q = _POSES
    c0 = seq.position.numpy().reshape(E, 2, 3)[:, 0]
    y, z = yz

    def world(x):
        return c0 + _rot(q, np.array([x, y, z]))

    ev = _run(CheckpointSet.from_gates(seq), [world(-0.2), world(0.2)], UpperLeftWindow())
    chk = GateSDFChecker(seq, E, UpperLeftWindow(), radius=0.05)
    chk.bind_inputs(_vec3(world(0.0)))
    chk.bind_window(wp.zeros(E, dtype=wp.int32, device=DEV))
    hit = chk.query().hit.numpy()
    sq = _run(CheckpointSet.from_gates(seq), [world(-0.2), world(0.2)], SquareFrame())
    np.testing.assert_array_equal(sq["passed"], np.ones(E))    # inside the square
    if opening_side:
        np.testing.assert_array_equal(ev["passed"], np.ones(E))
        np.testing.assert_array_equal(ev["next_checkpoint"], np.ones(E))
        np.testing.assert_array_equal(hit, np.zeros(E))
    else:
        np.testing.assert_array_equal(ev["passed"], np.zeros(E))
        np.testing.assert_array_equal(ev["next_checkpoint"], np.zeros(E))
        np.testing.assert_array_equal(hit, np.ones(E))
