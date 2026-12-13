import numpy as np
import pytest
import warp as wp

from tests._plugin_toys import ToyCircle
from tests.conftest import override_spec
from track_gen import PerEnvSeededRNG, TrackGenerator, presets
from track_gen.plugin import Stage, registry as reg


def test_bezier_is_registered():
    from track_gen._kernels import builtin_params
    from track_gen.plugin.stage import _is_stage

    assert "bezier" in reg.available("generator")
    spec = reg.get("generator", "bezier")
    assert _is_stage(spec) and spec.name == "bezier" and spec.kind == "generator"
    assert spec.Params is builtin_params.BezierParams


def test_existing_generators_are_capturable():
    for name in ("bezier", "polar", "hull", "voronoi", "checkpoint", "repulsive"):
        assert reg.describe("generator", name).capturable is True, name


def test_unknown_generator_raises_with_available_list():
    with pytest.raises(ValueError) as e:
        reg.get("generator", "does-not-exist")
    assert "bezier" in str(e.value)


def test_generator_scratch_names_do_not_shadow_pipeline_buffers(plugin_registry):
    E = 4
    n_max = 384
    flat = E * n_max
    plugin_registry.add(ToyCircle)
    spec = presets.track(generator=ToyCircle.name, num_envs=E, n_max=n_max, device="cpu")
    sentinel = -7.0
    decoys = {}

    class DecoyCircle(ToyCircle):
        def build(self, b, p):
            for name, n in (("w", flat), ("kappa", flat), ("z", flat), ("area_a", E), ("area_b", E)):
                arr = b.scratch(name, wp.float32, (n,))
                arr.fill_(sentinel)
                decoys[name] = arr
            return super().build(b, p)

    ref = TrackGenerator(spec, PerEnvSeededRNG(seeds=0, num_envs=E, device="cpu")).generate()
    ref_center = ref.center.numpy().copy()
    ref_valid = ref.valid.numpy().copy()

    override_spec(plugin_registry, DecoyCircle)
    got = TrackGenerator(spec, PerEnvSeededRNG(seeds=0, num_envs=E, device="cpu")).generate()

    assert set(decoys) == {"w", "kappa", "z", "area_a", "area_b"}
    for name, arr in decoys.items():
        assert (arr.numpy() == sentinel).all(), f"pipeline wrote generator field {name!r}"
    np.testing.assert_array_equal(got.center.numpy(), ref_center)
    np.testing.assert_array_equal(got.valid.numpy(), ref_valid)


def test_track_generator_uses_constructor_resolved_generator(plugin_registry):
    spec = presets.track(num_envs=1, device="cpu")
    rng = PerEnvSeededRNG(seeds=0, num_envs=1, device="cpu")
    gen = TrackGenerator(spec, rng)

    class FailingBezier(Stage):
        kind = "generator"
        name = "bezier"
        output = "centerline"
        writes = {"xy": "raw.xy"}

        def build(self, b, p):
            b.write("xy", wp.vec2f, per="raw")

            def enqueue(ctx):
                raise AssertionError("existing TrackGenerator used a later registry entry")
            return enqueue

    override_spec(plugin_registry, FailingBezier)
    gen.generate(1)
