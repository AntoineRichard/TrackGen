"""Immutable construction specs and the default invalid-output policy."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import warp as wp

from tests.conftest import DEVS
from track_gen import GateGenerator, TrackGenerator, presets
from track_gen.pipeline import BatchSpec, PipelineSpec
from track_gen.testing.capture import result_arrays


def test_batch_spec_and_pipeline_spec_are_frozen():
    spec = presets.track(num_envs=2, device="cpu")
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.batch.num_envs = 4
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.batch = BatchSpec(4, "cpu", 384)


@pytest.mark.parametrize("preset", [presets.track, presets.gates])
def test_presets_default_to_poison_and_allow_explicit_keep(preset):
    assert preset(num_envs=2, device="cpu").batch.on_invalid == "poison"
    assert preset(num_envs=2, device="cpu", on_invalid="keep").batch.on_invalid == "keep"


@pytest.mark.parametrize("preset", [presets.track, presets.gates])
@pytest.mark.parametrize("policy", ["drop", "", None, False])
def test_presets_reject_an_unknown_invalid_output_policy(preset, policy):
    with pytest.raises(ValueError, match="on_invalid must be 'keep' or 'poison'"):
        preset(num_envs=2, device="cpu", on_invalid=policy)


def test_automatic_spacing_preserves_numpy_scalar_rounding():
    width = np.float32(0.1234)
    spec = presets.track(num_envs=1, device="cpu", half_width=width)
    expected = float(0.6 * float(width))
    assert spec.stages[1].params["spacing"] == pytest.approx(expected)


@pytest.mark.parametrize("spacing", [None, 0.04])
def test_spec_spacing_resolves_before_stage_and_spec_serialization(spacing):
    spec = presets.track(num_envs=1, device="cpu", half_width=0.3, spacing=spacing)
    expected = 0.18 if spacing is None else spacing
    assert isinstance(spec.stages[1].params["spacing"], float)
    assert spec.stages[1].params["spacing"] == pytest.approx(expected)
    restored = PipelineSpec.from_dict(spec.to_dict())
    assert restored.stages[1].params["spacing"] == pytest.approx(expected)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("spacing", [None, 0.04])
def test_automatic_spacing_matches_a_fresh_explicit_spacing_generator(dev, spacing):
    automatic_spec = presets.track(generator="polar", device=dev, num_envs=2,
                                   half_width=0.1, spacing=spacing, on_invalid="keep")
    explicit_spec = presets.track(generator="polar", device=dev, num_envs=2,
                                  half_width=0.1,
                                  spacing=0.06 if spacing is None else spacing,
                                  on_invalid="keep")
    automatic_gen = TrackGenerator(automatic_spec, seeds=7)
    explicit_gen = TrackGenerator(explicit_spec, seeds=7)
    mask = wp.array(np.array([1, 0], dtype=np.int32), device=dev)
    for options in ({}, {"advance": True, "mask": mask}):
        actual = result_arrays(automatic_gen.generate(**options))
        expected = result_arrays(explicit_gen.generate(**options))
        assert actual.keys() == expected.keys()
        for name in actual:
            assert actual[name].numpy().tobytes() == expected[name].numpy().tobytes(), name


@pytest.mark.parametrize("kind", ["track", "gates"])
@pytest.mark.parametrize("policy", ["poison", "keep"])
def test_policy_survives_spec_serialization_round_trips(kind, policy):
    preset = presets.track if kind == "track" else presets.gates
    spec = preset(device="cpu", num_envs=2, on_invalid=policy)
    assert spec.batch.on_invalid == policy
    assert PipelineSpec.from_dict(spec.to_dict()).batch.on_invalid == policy


@pytest.mark.parametrize("kind", ["track", "gates"])
def test_default_policy_poisons_invalid_rows_and_explicit_keep_preserves_geometry(kind):
    if kind == "track":
        preset, facade = presets.track, TrackGenerator
        options = {"n_max": 8}
        geometry = "center"
    else:
        preset, facade = presets.gates, GateGenerator
        options = {"gate_radius": 100.0, "gate_solve_iters": 0}
        geometry = "position"
    poisoned = facade(preset(device="cpu", num_envs=2, **options), seeds=5).generate()
    kept = facade(preset(device="cpu", num_envs=2, on_invalid="keep", **options),
                  seeds=5).generate()
    assert poisoned.valid.numpy().tolist() == kept.valid.numpy().tolist() == [0, 0]
    assert poisoned.count.numpy().tolist() == [0, 0]
    assert (kept.count.numpy() > 0).all()
    assert np.isnan(getattr(poisoned, geometry).numpy()).all()
    assert np.isfinite(getattr(kept, geometry).numpy()).any()
    np.testing.assert_array_equal(poisoned.fail_mask.numpy(), kept.fail_mask.numpy())


def test_missing_serialized_policy_uses_the_poison_default():
    assert BatchSpec(2, "cpu", 384).on_invalid == "poison"
    for preset in (presets.track, presets.gates):
        spec = preset(num_envs=2, device="cpu")
        assert spec.batch.on_invalid == "poison"
        data = spec.to_dict()
        del data["batch"]["on_invalid"]
        assert PipelineSpec.from_dict(data).batch.on_invalid == "poison"


@pytest.mark.parametrize("kind", ["track", "gates"])
def test_facade_spec_property_rebuilds_equivalent_generator(kind):
    if kind == "track":
        spec = presets.track(device="cpu", num_envs=2, generator="polar", half_width=0.12)
        gen = TrackGenerator(spec, seeds=11)
        rebuilt = TrackGenerator(gen.spec, seeds=11)
    else:
        spec = presets.gates(device="cpu", num_envs=2, generator="polar", gate_width=0.4)
        gen = GateGenerator(spec, seeds=11)
        rebuilt = GateGenerator(gen.spec, seeds=11)
    assert gen.spec == spec
    assert not hasattr(gen, "config")
    a = result_arrays(gen.generate())
    b = result_arrays(rebuilt.generate())
    assert a.keys() == b.keys()
    for name in a:
        assert a[name].numpy().tobytes() == b[name].numpy().tobytes(), name
