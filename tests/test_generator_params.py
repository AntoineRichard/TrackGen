"""Built-in generator Params: defaults, dynamic sets, schemas, byte-identity of dict vs
Params instance configuration, gate capacity, and Stage plugin Params. CPU only."""
from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from tests._plugin_toys import (
    TOY_CIRCLE,
    TOY_LOBED,
    ToyLobedParams,
)
from track_gen import (
    GateGenerator,
    PerEnvSeededRNG,
    TrackGenerator,
    presets,
)
from track_gen._kernels import builtin_params as bp
from track_gen.pipeline._binding import bind_generator
from track_gen.plugin import NoParams, registry

E = 4
DEV = "cpu"
TRACK_FIELDS = ("outer", "center", "inner", "tangent", "normal", "arclen", "length",
                "valid", "count", "winding", "truncated", "generation")
GATE_FIELDS = ("position", "tangent", "forward", "orientation", "half_size", "left",
               "right", "valid", "count", "generation")

TRACK_PARAMS = {
    "bezier": bp.BezierParams, "hull": bp.HullParams, "polar": bp.PolarParams,
    "voronoi": bp.VoronoiParams, "checkpoint": bp.CheckpointParams,
    "repulsive": bp.RepulsiveParams,
}
GATE_PARAMS = {
    "bezier": bp.PointGateParams, "hull": bp.PointGateParams, "polar": bp.PolarGateParams,
    "voronoi": bp.VoronoiGateParams, "checkpoint": bp.CheckpointGateParams,
}
ALL_SPECS = [("generator", n, P) for n, P in TRACK_PARAMS.items()] + \
            [("gate_generator", n, P) for n, P in GATE_PARAMS.items()]

DYNAMIC = {
    ("generator", "bezier"): {"min_num_points", "rad", "handle_clamp_frac", "size"},
    ("generator", "hull"): {"min_num_points", "hull_displacement", "size"},
    ("generator", "polar"): {"polar_radial_jitter", "polar_angular_jitter", "size"},
    ("generator", "voronoi"): {"voronoi_radial_variation", "voronoi_angular_jitter",
                               "size"},
    ("generator", "checkpoint"): {"checkpoint_radius_min_frac", "checkpoint_angle_jitter",
                                  "checkpoint_turn_rate", "size"},
    ("generator", "repulsive"): {"size"},
    ("gate_generator", "bezier"): {"size"},
    ("gate_generator", "hull"): {"size"},
    ("gate_generator", "polar"): {"polar_radial_jitter", "polar_angular_jitter"},
    ("gate_generator", "voronoi"): {"voronoi_radial_variation", "voronoi_angular_jitter"},
    ("gate_generator", "checkpoint"): {"checkpoint_radius_min_frac",
                                       "checkpoint_angle_jitter"},
}


def _rng(n=E, seed=5):
    return PerEnvSeededRNG(seeds=seed, num_envs=n, device=DEV)


@pytest.mark.parametrize("kind,name,P", ALL_SPECS, ids=[f"{k}-{n}" for k, n, _ in ALL_SPECS])
def test_builtin_params_class_and_schema(kind, name, P):
    from track_gen.plugin._registry import _params_class

    assert _params_class(registry.get(kind, name)) is P
    dynamic = DYNAMIC.get((kind, name), set())
    for f in dataclasses.fields(P):
        assert f.metadata["tg"] == ("dynamic" if f.name in dynamic else "static"), f.name
    schema = registry.describe(kind, name).params_schema
    assert list(schema["properties"]) == [f.name for f in dataclasses.fields(P)]
    for field, prop in schema["properties"].items():
        if field in dynamic:
            dtype = "int32" if field == "min_num_points" else "float32"
            assert prop.get("x-dynamic") is True and prop["x-dtype"] == dtype, field
        else:
            assert prop.get("x-static") is True, field
    json.dumps(schema)


def test_ownership_partitions_the_generator_fields():
    for P in list(TRACK_PARAMS.values()) + list(GATE_PARAMS.values()):
        names = {f.name for f in dataclasses.fields(P)}
        assert not names & {"scale", "num_points", "num_envs", "device", "generator",
                            "min_angle", "generator_params"}


TRACK_CASES = {
    "bezier": ({}, dict(min_num_points=7, max_num_points=11, rad=0.3, edgy=0.2)),
    "bezier_fallback": ({}, dict(rad=0.49, min_num_points=10)),
    "hull": ({}, dict(hull_displacement=0.25, min_num_points=8)),
    "polar": ({}, dict(polar_num_knots=9, polar_radial_jitter=0.4)),
    "voronoi": ({}, dict(voronoi_control_points=14, voronoi_site_layout="mixed")),
    "checkpoint": ({}, dict(checkpoint_count=10, checkpoint_best_of_k=2)),
    "repulsive": (dict(n_max=384, half_width=0.1),
                  dict(repulsive_stages=(16, 32, 64))),
}


def _track(spec, n, crossers=False):
    tg = TrackGenerator(spec, _rng(n))
    track = tg.generate()
    if crossers:
        scratch = tg.program._gen_scratch.scratch
        c = scratch.get("scratch:generator/gen_crossers",
                        scratch.get("scratch:generator/crossers"))
        assert (c.numpy() > 0).any()
    return {f: getattr(track, f).numpy().tobytes() for f in TRACK_FIELDS}


@pytest.mark.parametrize("case", sorted(TRACK_CASES))
def test_dict_and_instance_generator_params_are_byte_identical(case):
    gen = case.split("_")[0]
    core, knobs = TRACK_CASES[case]
    n = 2 if gen == "repulsive" else 32 if case.endswith("_fallback") else E
    as_dict = presets.track(generator=gen, device=DEV, num_envs=n,
                            generator_params=dict(knobs), **core)
    ref = _track(as_dict, n, crossers=case.endswith("_fallback"))
    inst = TRACK_PARAMS[gen](**knobs)
    as_inst = presets.track(generator=gen, device=DEV, num_envs=n,
                            generator_params=inst, **core)
    assert _track(as_inst, n) == ref
    if gen != "repulsive":
        assert _track(presets.track(generator=gen, device=DEV, num_envs=n, **core), n) != ref


GATE_CASES = {
    "bezier": dict(min_num_points=6, max_num_points=9),
    "hull": dict(min_point_distance=0.08),
    "polar": dict(polar_num_knots=9, polar_angular_jitter=0.2),
    "voronoi": dict(voronoi_control_points=10, voronoi_site_layout="ring"),
    "checkpoint": dict(checkpoint_count=8, checkpoint_angle_jitter=0.3),
}


def _gates(spec):
    seq = GateGenerator(spec, _rng()).generate()
    return {f: getattr(seq, f).numpy().tobytes() for f in GATE_FIELDS}


@pytest.mark.parametrize("gen", sorted(GATE_CASES))
def test_dict_and_instance_gate_generator_params_are_byte_identical(gen):
    knobs = GATE_CASES[gen]
    base = dict(generator=gen, device=DEV, num_envs=E, gate_width=0.05)
    ref = _gates(presets.gates(**base, generator_params=dict(knobs)))
    inst = GATE_PARAMS[gen](**knobs)
    assert _gates(presets.gates(**base, generator_params=inst)) == ref
    assert _gates(presets.gates(**base)) != ref


def test_gate_capacity_sees_generator_params():
    spec = presets.gates(generator="polar", device=DEV, num_envs=E, order="raw",
                         generator_params={"polar_num_knots": 9})
    gen = GateGenerator(spec, _rng())
    assert gen.generate().count.numpy().tolist() == [9] * E
    assert gen.params["generator"].params == bp.PolarGateParams(polar_num_knots=9)
    with pytest.raises(ValueError, match="max_gates=8 is too small"):
        GateGenerator(presets.gates(generator="voronoi", device=DEV, num_envs=E,
                                    max_gates=8, generator_params={
                                        "voronoi_control_points": 10}), _rng())


def test_a_json_mapping_resolves_like_the_instance():
    spec = presets.track(generator="repulsive", num_envs=1, device=DEV,
                         generator_params={"repulsive_stages": [16, 32, 64]})
    binding = bind_generator(spec, registry=registry)
    assert binding.params.repulsive_stages == (16, 32, 64)
    hash(binding.params)


def test_generator_params_fills_defaults_for_omitted_keys():
    spec = presets.track(generator="voronoi", num_envs=E, device=DEV,
                         generator_params={"voronoi_control_points": 12})
    binding = bind_generator(spec, registry=registry)
    assert binding.params == bp.VoronoiParams(voronoi_control_points=12)
    assert binding.params.voronoi_num_sites == 256


def test_wrong_params_type_raises_type_error():
    spec = presets.track(generator="polar", num_envs=E, device=DEV,
                         generator_params=bp.BezierParams(rad=0.3))
    with pytest.raises(TypeError, match="must be a PolarParams"):
        TrackGenerator(spec, _rng())


def test_unknown_generator_error_comes_before_params():
    with pytest.raises(ValueError, match="unknown generator 'nope'"):
        TrackGenerator(presets.track(generator="nope", num_envs=E, device=DEV,
                                     generator_params={"x": 1}), _rng())


def test_spec_round_trips_and_dynamic_params_are_live():
    spec = presets.track(generator="checkpoint", num_envs=E, device=DEV,
                         generator_params={"checkpoint_count": 9})
    gen = TrackGenerator(spec, _rng())
    assert gen.spec == spec
    again = TrackGenerator(gen.spec, _rng())
    a, b = gen.generate(), again.generate()
    for f in TRACK_FIELDS:
        assert getattr(a, f).numpy().tobytes() == getattr(b, f).numpy().tobytes(), f

    hull_spec = presets.track(generator="hull", num_envs=E, device=DEV,
                              generator_params={"hull_displacement": 0.3})
    gen = TrackGenerator(hull_spec, _rng())
    assert gen.params["generator"].params == bp.HullParams(hull_displacement=0.3)
    assert list(gen.params["generator"]) == ["min_num_points", "hull_displacement", "size"]
    live = gen.params["generator"]["hull_displacement"]
    assert live.numpy().tolist() == [np.float32(0.3)] * E
    gen.params["generator"].set("hull_displacement", 0.2)
    assert live.numpy().tolist() == [np.float32(0.2)] * E
    gen.params["generator"].set("min_num_points", 5)
    assert gen.params["generator"]["min_num_points"].numpy().tolist() == [5] * E
    with pytest.raises(KeyError, match="static"):
        gen.params["generator"].set("max_num_points", 12)


def test_stage_without_params():
    registry.add(TOY_CIRCLE)
    gen = TrackGenerator(presets.track(generator="toy.circle", num_envs=E, device=DEV), _rng())
    assert gen.generate().valid.numpy().tolist() == [1] * E
    assert gen.params["generator"].params == NoParams()
    assert registry.describe("generator", "toy.circle").params_schema == {}
    with pytest.raises(ValueError, match="generator 'toy.circle' takes no params"):
        TrackGenerator(presets.track(generator="toy.circle", num_envs=E, device=DEV,
                                     generator_params={"lobes": 3}), _rng())
    TrackGenerator(presets.track(generator="toy.circle", num_envs=E, device=DEV,
                                 generator_params={}), _rng())


def test_stage_with_static_params_reads_generator_params():
    registry.add(TOY_LOBED)
    schema = registry.describe("generator", "toy.lobed").params_schema
    assert schema["properties"]["lobes"]["minimum"] == 2
    gen = TrackGenerator(presets.track(generator="toy.lobed", num_envs=E, device=DEV), _rng())
    assert gen.params["generator"].params == ToyLobedParams()
    a = gen.generate().center.numpy().copy()
    gen3 = TrackGenerator(presets.track(generator="toy.lobed", num_envs=E, device=DEV,
                                        generator_params={"lobes": 3}), _rng())
    assert gen3.params["generator"].params == ToyLobedParams(lobes=3)
    assert not np.array_equal(np.nan_to_num(a), np.nan_to_num(gen3.generate().center.numpy()))
    with pytest.raises(ValueError, match=r"ToyLobedParams.lobes must be in \[2, 12\]"):
        TrackGenerator(presets.track(generator="toy.lobed", num_envs=E, device=DEV,
                                     generator_params={"lobes": 1}), _rng())


def test_builtin_schemas():
    props = registry.describe("generator", "voronoi").params_schema["properties"]
    assert props["voronoi_site_layout"]["enum"] == ["ring", "void_ring", "clustered", "mixed"]
    assert props["voronoi_site_layout"]["type"] == "string"
    assert props["voronoi_control_points"]["minimum"] == 6
    assert props["voronoi_control_points"]["type"] == "integer"
    dyn = DYNAMIC[("generator", "voronoi")]
    assert all(p.get("x-static") is True for k, p in props.items() if k not in dyn)
    assert (props["size"]["minimum"], props["size"]["maximum"]) == (0.1, 10.0)
    assert props["voronoi_angular_jitter"]["x-dynamic"] is True
    assert (props["voronoi_angular_jitter"]["minimum"],
            props["voronoi_angular_jitter"]["maximum"]) == (0.0, math.pi)
    gate = registry.describe("gate_generator", "voronoi").params_schema["properties"]
    assert gate["voronoi_control_points"]["minimum"] == 3
    rep = registry.describe("generator", "repulsive").params_schema["properties"]
    assert rep["repulsive_stages"]["type"] == "array"
    assert rep["repulsive_stages"]["default"] == [64, 128, 256]
    bez = registry.describe("generator", "bezier").params_schema["properties"]
    assert bez["min_point_distance"]["maximum"] == 0.5
    polar = registry.describe("generator", "polar").params_schema["properties"]
    assert (polar["polar_radial_jitter"]["minimum"],
            polar["polar_radial_jitter"]["maximum"]) == (0.0, 0.85)
