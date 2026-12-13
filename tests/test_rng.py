import numpy as np
import pytest
import warp as wp

from track_gen._kernels.rng_utils import PerEnvSeededRNG
from track_gen.exec import LaunchContext


def _rng(num_envs=4, seed=0):
    return PerEnvSeededRNG(seeds=seed, num_envs=num_envs, device="cpu")


def test_int_seed_expands_to_distinct_per_env_int32_seeds():
    rng = _rng(num_envs=5, seed=10)
    assert rng.num_envs == 5
    assert rng.device == "cpu"
    assert rng.seeds_warp.dtype == wp.int32
    np.testing.assert_array_equal(rng.seeds_warp.numpy(), np.array([10, 11, 12, 13, 14], dtype=np.int32))


def test_wp_array_seed_binds_without_copying():
    arr = wp.array(np.array([7, 42, 99], dtype=np.int32), dtype=wp.int32, device="cpu")
    rng = PerEnvSeededRNG(seeds=arr, num_envs=3, device="cpu")
    assert rng.seeds_warp.ptr == arr.ptr
    assert rng.num_envs == 3
    assert rng.device == "cpu"


def test_set_seeds_warp_full_and_partial_ids_in_place():
    arr = wp.array(np.array([1, 2, 3, 4], dtype=np.int32), dtype=wp.int32, device="cpu")
    rng = PerEnvSeededRNG(seeds=arr, num_envs=4, device="cpu")

    full = wp.array(np.array([50, 60, 70, 80], dtype=np.int32), dtype=wp.int32, device="cpu")
    rng.set_seeds_warp(full, None)
    np.testing.assert_array_equal(rng.seeds_warp.numpy(), [50, 60, 70, 80])
    assert rng.seeds_warp.ptr == arr.ptr

    sub = wp.array(np.array([99, 101], dtype=np.int32), dtype=wp.int32, device="cpu")
    ids = wp.array(np.array([1, 3], dtype=np.int32), dtype=wp.int32, device="cpu")
    rng.set_seeds_warp(sub, ids)
    np.testing.assert_array_equal(rng.seeds_warp.numpy(), [50, 99, 70, 101])
    assert rng.seeds_warp.ptr == arr.ptr


def test_set_seeds_warp_accepts_explicit_ctx_and_rejects_stream_and_ctx_together():
    rng = _rng(num_envs=3, seed=0)
    new_seeds = wp.array(np.array([11, 22, 33], dtype=np.int32), dtype=wp.int32, device="cpu")
    ctx = LaunchContext.current("cpu")
    rng.set_seeds_warp(new_seeds, None, ctx=ctx)
    np.testing.assert_array_equal(rng.seeds_warp.numpy(), [11, 22, 33])

    with pytest.raises(TypeError, match="stream.*ctx|not both"):
        rng.set_seeds_warp(new_seeds, None, stream="torch", ctx=ctx)


def test_slim_rng_exposes_no_states_or_legacy_warp_samplers():
    rng = _rng(num_envs=2, seed=7)
    assert not hasattr(rng, "states_warp")
    assert not hasattr(rng, "to_tuple")
    for kind in ("uniform", "sign", "integer", "normal", "poisson", "quaternion"):
        assert not hasattr(rng, f"sample_{kind}_warp"), f"sample_{kind}_warp must be removed"


def test_rng_validates_init_and_set_seeds_warp_inputs():
    # numpy integer scalars expand like Python int.
    rng_np = PerEnvSeededRNG(seeds=np.int32(5), num_envs=3, device="cpu")
    np.testing.assert_array_equal(rng_np.seeds_warp.numpy(), [5, 6, 7])

    # Invalid seeds at __init__ raise immediately.
    with pytest.raises(TypeError):
        PerEnvSeededRNG(seeds=True, num_envs=3, device="cpu")
    with pytest.raises(TypeError):
        PerEnvSeededRNG(seeds=np.array([1, 2, 3], dtype=np.int32), num_envs=3, device="cpu")
    with pytest.raises(ValueError, match="shape"):
        PerEnvSeededRNG(
            seeds=wp.zeros(2, dtype=wp.int32, device="cpu"), num_envs=3, device="cpu"
        )
    with pytest.raises(ValueError, match="dtype"):
        PerEnvSeededRNG(
            seeds=wp.zeros(3, dtype=wp.float32, device="cpu"), num_envs=3, device="cpu"
        )

    # set_seeds_warp validates ctx type, array dtype/shape, and len(seeds) == len(ids).
    rng = _rng(num_envs=4, seed=0)
    good4 = wp.array(np.array([1, 2, 3, 4], dtype=np.int32), dtype=wp.int32, device="cpu")
    bad3 = wp.array(np.array([1, 2, 3], dtype=np.int32), dtype=wp.int32, device="cpu")
    bad_f32 = wp.zeros(4, dtype=wp.float32, device="cpu")
    ids2 = wp.array(np.array([0, 2], dtype=np.int32), dtype=wp.int32, device="cpu")

    with pytest.raises(TypeError, match="LaunchContext"):
        rng.set_seeds_warp(good4, None, ctx="not-a-ctx")
    with pytest.raises(ValueError, match="length|shape"):
        rng.set_seeds_warp(bad3, None)
    with pytest.raises(ValueError, match="length|shape"):
        rng.set_seeds_warp(bad3, ids2)
    with pytest.raises(ValueError, match="dtype"):
        rng.set_seeds_warp(bad_f32, None)
    with pytest.raises(TypeError):
        rng.set_seeds_warp(np.array([1, 2, 3, 4], dtype=np.int32), None)
