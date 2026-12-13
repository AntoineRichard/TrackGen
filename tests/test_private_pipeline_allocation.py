"""Private numeric composition keeps all elevation storage stable after construction."""
import numpy as np
import pytest
import warp as wp

from track_gen import TrackGenerator, presets
from tests._oracle.config import OracleConfig
from tests._reference_generators import warp_pipeline
from track_gen.exec import LaunchContext


@pytest.mark.parametrize("profile", ["noise", "uniform", "random_walk"])
@pytest.mark.parametrize("source", ["allocator", "program_view"])
def test_private_composition_reuses_elevation_arrays(profile, source, monkeypatch):
    seed = wp.array(np.array([3, 9], dtype=np.int32), dtype=wp.int32, device="cpu")
    ctx = LaunchContext.for_call("cpu")
    if source == "allocator":
        cfg = OracleConfig(device="cpu", num_envs=2, num_points=32, N_max=128,
                           relax_enable=False, z_profile=profile, z_min=-0.2, z_max=0.3)
        out, scratch = warp_pipeline._inflate_warp_alloc(cfg, seed=seed)
        warp_pipeline._run_pipeline(cfg, seed, out=out, scratch=scratch, ctx=ctx)
        pointers = {name: array.ptr for name, array in scratch.inflate.z_dyn.items()}
        center = out.center.numpy().tobytes()

        def forbidden(*args, **kwargs):
            raise AssertionError("a warmed private composition allocated device storage")

        with monkeypatch.context() as guard:
            for name in ("empty", "zeros", "full", "empty_like", "zeros_like", "clone"):
                guard.setattr(wp, name, forbidden)
            warp_pipeline._run_pipeline(cfg, seed, out=out, scratch=scratch, ctx=ctx)
        assert {name: array.ptr for name, array in scratch.inflate.z_dyn.items()} == pointers
        assert out.center.numpy().tobytes() == center
    else:
        spec = presets.track(device="cpu", num_envs=2, num_points=32, n_max=128,
                             relax=None, elevation=(profile, {"z_min": -0.2, "z_max": 0.3}))
        gen = TrackGenerator(spec, seeds=seed)
        out = gen.generate()
        effective = gen.params["elevation"]
        pointers = {name: effective.in_effect(name).ptr for name in effective}
        center = out.center.numpy().tobytes()

        def forbidden(*args, **kwargs):
            raise AssertionError("a warmed TrackGenerator allocated device storage")

        with monkeypatch.context() as guard:
            for name in ("empty", "zeros", "full", "empty_like", "zeros_like", "clone"):
                guard.setattr(wp, name, forbidden)
            gen.generate()
        assert {name: effective.in_effect(name).ptr for name in effective} == pointers
        assert out.center.numpy().tobytes() == center
