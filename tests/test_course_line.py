import numpy as np
import warp as wp

from track_gen import presets
from track_gen._kernels.course_line import CourseLine
from track_gen._facades.gate_generator import GateGenerator
from track_gen._kernels.rng_utils import PerEnvSeededRNG
from track_gen._types import Layout
from track_gen.results import GateSequence

E = 4


def _two_gate_seq():
    """One valid env with count=2 (< 3, below the CR minimum)."""
    E1, G = 1, 4
    n = E1 * G
    nan3 = np.full(3, np.nan, np.float32)
    pos = np.tile(nan3, (n, 1)); tan = pos.copy()
    left = pos.copy(); right = pos.copy()
    quat = np.tile(np.full(4, np.nan, np.float32), (n, 1))
    hs = np.full(n, np.nan, np.float32)
    pos[0] = (0, 0, 0); tan[0] = (1, 0, 0)
    quat[0] = (0, 0, 0, 1)
    hs[0] = 1.0
    left[0] = (0, 1, 0); right[0] = (0, -1, 0)
    pos[1] = (1, 0, 0); tan[1] = (1, 0, 0)
    quat[1] = (0, 0, 0, 1)
    hs[1] = 1.0
    left[1] = (1, 1, 0); right[1] = (1, -1, 0)
    dev = "cpu"
    return GateSequence(
        position=wp.array(pos, dtype=wp.vec3f, device=dev),
        tangent=wp.array(tan, dtype=wp.vec3f, device=dev),
        forward=wp.array(tan, dtype=wp.vec3f, device=dev),
        orientation=wp.array(quat, dtype=wp.quatf, device=dev),
        half_size=wp.array(hs, dtype=wp.float32, device=dev),
        left=wp.array(left, dtype=wp.vec3f, device=dev),
        right=wp.array(right, dtype=wp.vec3f, device=dev),
        valid=wp.array(np.array([1], np.int32), device=dev),
        count=wp.array(np.array([2], np.int32), device=dev),
        generation=wp.zeros(E1, dtype=wp.int32, device=dev),
        fail_mask=wp.zeros(E1, dtype=wp.int32, device=dev),
        layout=Layout(E1, G, dev),
    )


def test_n_lt_3_marks_invalid_zero_count():
    """A valid GateSequence with count=2 (below the CR minimum of 3) must
    NOT claim CourseLine validity: contract drift here silently NaNs
    StepResult.frame downstream (see final-review fix)."""
    seq = _two_gate_seq()
    line = CourseLine(seq, samples_per_gate=4)
    line.refresh()
    assert line.centerline.valid.numpy()[0] == 0
    assert line.centerline.count.numpy()[0] == 0
    center = line.centerline.center.numpy()
    assert np.isnan(center).all()


def _seq(elevation="flat"):
    spec = presets.gates(device="cpu", num_envs=E, gate_width=0.05, elevation=elevation)
    rng = PerEnvSeededRNG(seeds=3, num_envs=E, device="cpu")
    return GateGenerator(spec, rng).generate(), spec


def test_interpolates_gate_anchors():
    seq, spec = _seq(elevation=("random_walk", {"z_base": 1.0, "z_min": 0.2,
                                                "z_max": 2.0, "z_max_step": 0.4}))
    line = CourseLine(seq, samples_per_gate=8)
    line.refresh()
    G, spg = int(spec.batch.max_gates), 8
    n_max = G * spg
    ctr = line.centerline.center.numpy().reshape(E, n_max, 3)
    gp = seq.position.numpy().reshape(E, G, 3)
    for e in np.flatnonzero(seq.valid.numpy()):
        n = int(seq.count.numpy()[e])
        for i in range(n):
            # sample j = i*spg sits exactly on gate i (CR interpolates knots)
            np.testing.assert_allclose(ctr[e, i * spg], gp[e, i], atol=1e-5)


def test_arclen_monotone_and_closed():
    seq, spec = _seq(elevation=("uniform", {"z_min": 0.5, "z_max": 1.5}))
    line = CourseLine(seq, samples_per_gate=8)
    line.refresh()
    n_max = int(spec.batch.max_gates) * 8
    arc = line.centerline.arclen.numpy().reshape(E, n_max)
    length = line.centerline.length.numpy()
    cnt = line.centerline.count.numpy()
    for e in np.flatnonzero(seq.valid.numpy()):
        m = int(cnt[e])
        a = arc[e, :m]
        assert (np.diff(a) > 0).all()
        assert length[e] > a[-1] > 0.0


def test_refresh_tracks_regeneration():
    seq, spec = _seq(elevation=("uniform", {"z_min": 0.5, "z_max": 1.5}))
    line = CourseLine(seq, samples_per_gate=4)
    line.refresh()
    before = line.centerline.center.numpy().copy()
    rng2 = PerEnvSeededRNG(seeds=99, num_envs=E, device="cpu")
    seq2 = GateGenerator(spec, rng2).generate()
    line2 = CourseLine(seq2, samples_per_gate=4)
    line2.refresh()
    assert not np.allclose(before, line2.centerline.center.numpy(), equal_nan=True)
