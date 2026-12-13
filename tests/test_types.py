"""Spec / Params defaults, validation rules, and result dataclass construction."""
from __future__ import annotations

import math

import pytest

from track_gen import GateGenerator, PerEnvSeededRNG, TrackGenerator, presets
from track_gen._kernels.builtin_params import (
    BezierParams,
    CheckpointParams,
    HullParams,
    PolarParams,
    RepulsiveParams,
    VoronoiParams,
)
from track_gen.pipeline import PipelineSpec, PlanError
from track_gen.results import GateSequence, Layout, Track


def test_track_preset_and_builtin_param_defaults():
    spec = presets.track(num_envs=1, device="cpu")
    assert spec.batch.max_gates is None
    assert spec.batch.num_envs == 1
    assert spec.batch.device == "cpu"
    assert spec.batch.n_max == 384
    assert spec.batch.scale == 1.0
    assert spec.batch.on_invalid == "poison"
    assert spec.stages[0].kind == "generator"
    assert spec.stages[0].name == "bezier"
    # Bezier params
    bp = BezierParams()
    assert bp.min_num_points == 9
    assert bp.max_num_points == 13
    assert bp.num_points_per_segment == 30
    assert bp.min_point_distance == 0.05
    assert bp.rad == 0.4
    assert bp.handle_clamp_frac == 0.4
    assert bp.edgy == 0.0
    # Polar params
    pp = PolarParams()
    assert pp.polar_num_knots == 12
    assert pp.polar_radial_jitter == 0.60
    assert pp.polar_angular_jitter == 0.30
    # Hull params
    assert HullParams().hull_displacement == 0.15
    # Voronoi params
    vp = VoronoiParams()
    assert vp.voronoi_num_sites == 256
    assert vp.voronoi_site_layout == "void_ring"
    assert vp.voronoi_control_points == 18
    assert vp.voronoi_radial_variation == 0.62
    assert vp.voronoi_angular_jitter == 0.08
    # Checkpoint params
    assert CheckpointParams().checkpoint_count == 12
    # Spacing defaults to 0.6 * half_width
    assert math.isclose(spec.stages[1].params["spacing"], 0.6 * 0.1)


def test_spec_overrides_round_trip():
    spec = presets.track(generator="polar", num_envs=32, device="cpu", num_points=128,
                         half_width=0.25, spacing=0.05, n_max=512)
    assert PipelineSpec.from_dict(spec.to_dict()).to_dict() == spec.to_dict()


def test_repulsive_params_defaults_and_custom_stages_without_num_points():
    rp = RepulsiveParams()
    assert rp.repulsive_grow_mult_min == 2.0
    assert rp.repulsive_grow_mult_max == 3.0
    assert rp.repulsive_domain_frac == 0.35
    assert rp.repulsive_domain_init_ratio == 4.0
    assert rp.repulsive_obstacle_count_min == 8
    assert rp.repulsive_obstacle_count_max == 12
    assert rp.repulsive_ratchet_rate == 0.012
    assert rp.repulsive_stages == (64, 128, 256)
    # Custom repulsive_stages without specifying num_points works cleanly:
    # Repulsive.capacity() returns {"raw": stages[-1]}.
    spec = presets.track(
        generator="repulsive", num_envs=2, device="cpu",
        generator_params={"repulsive_stages": (32, 64, 128), "repulsive_settle_iters": 2},
    )
    gen = TrackGenerator(spec, seeds=0)
    assert gen.program.tap("raw.xy", after="generator").shape == (2 * 128,)
    tr = gen.generate()
    assert tr.layout.num_envs == 2


# ---------------------------------------------------------------------------------------
# Generator-specific Params.validate() rules fire at TrackGenerator / GateGenerator build.
# ---------------------------------------------------------------------------------------

TRACK_RULES = [
    ("voronoi", dict(voronoi_num_sites=12, voronoi_control_points=18), "voronoi_num_sites"),
    ("voronoi", dict(voronoi_site_layout="bad-layout"), "voronoi_site_layout"),
    ("voronoi", dict(voronoi_control_points=5), "voronoi_control_points"),
    ("voronoi", dict(voronoi_radial_variation=-0.1), "voronoi_radial_variation"),
    ("voronoi", dict(voronoi_angular_jitter=-0.1), "voronoi_angular_jitter"),
    ("voronoi", dict(num_points_per_segment=1), "num_points_per_segment"),
    ("polar", dict(num_points_per_segment=1), "num_points_per_segment"),
    ("bezier", dict(min_num_points=1), "min_num_points"),
    ("bezier", dict(min_num_points=13, max_num_points=9), "max_num_points"),
    ("bezier", dict(min_point_distance=0.0), "min_point_distance"),
    ("bezier", dict(min_point_distance=0.6), "min_point_distance"),
    ("bezier", dict(num_points_per_segment=1), "num_points_per_segment"),
    ("hull", dict(min_num_points=1), "min_num_points"),
    ("hull", dict(min_point_distance=0.6), "min_point_distance"),
    ("repulsive", dict(repulsive_grow_mult_min=0.9), "repulsive_grow_mult_min"),
    ("repulsive", dict(repulsive_grow_mult_min=1.0, repulsive_grow_mult_max=1.0),
     "repulsive_grow_mult_max"),
    ("repulsive", dict(repulsive_settle_iters=0), "repulsive_settle_iters"),
    ("repulsive", dict(repulsive_resample_every=0), "repulsive_resample_every"),
    ("repulsive", dict(repulsive_stall_window=0), "repulsive_stall_window"),
    ("repulsive", dict(repulsive_grow_mult_min=5.5, repulsive_grow_mult_max=4.5),
     "repulsive_grow_mult"),
    ("repulsive", dict(repulsive_obstacle_radius_min_frac=0.05,
                       repulsive_obstacle_radius_max_frac=0.02),
     "repulsive_obstacle_radius"),
    ("repulsive", dict(repulsive_obstacle_count_min=0), "repulsive_obstacle_count_min"),
    ("repulsive", dict(repulsive_obstacle_count_min=12, repulsive_obstacle_count_max=8),
     "repulsive_obstacle_count"),
    ("repulsive", dict(repulsive_domain_init_ratio=1.0), "repulsive_domain_init_ratio"),
    ("repulsive", dict(repulsive_domain_frac=0.0), "repulsive_domain_frac"),
    ("repulsive", dict(repulsive_ratchet_rate=0.0), "repulsive_ratchet_rate"),
    ("repulsive", dict(repulsive_alpha=0.0), "repulsive_alpha"),
    ("repulsive", dict(repulsive_beta=-1.0), "repulsive_beta"),
    ("repulsive", dict(repulsive_stages=(128, 128, 256)), "repulsive_stages"),
    ("repulsive", dict(repulsive_stages=(64, 130, 256)), "repulsive_stages"),
    ("checkpoint", dict(checkpoint_count=2), "checkpoint_count"),
    ("checkpoint", dict(checkpoint_best_of_k=0), "checkpoint_best_of_k"),
    ("checkpoint", dict(checkpoint_radius_min_frac=1.0), "checkpoint_radius_min_frac"),
]

GATE_RULES = [
    ("bezier", dict(min_point_distance=0.0), "min_point_distance"),
    ("hull", dict(min_num_points=1), "min_num_points"),
    ("bezier", dict(min_num_points=13, max_num_points=9), "max_num_points"),
    ("voronoi", dict(voronoi_control_points=2), "voronoi_control_points"),
    ("voronoi", dict(voronoi_num_sites=4, voronoi_control_points=8), "voronoi_num_sites"),
    ("voronoi", dict(voronoi_radial_variation=-0.1), "voronoi_radial_variation"),
    ("voronoi", dict(voronoi_angular_jitter=-0.1), "voronoi_angular_jitter"),
    ("voronoi", dict(voronoi_site_layout="spiral"), "voronoi_site_layout"),
    ("checkpoint", dict(checkpoint_count=2), "checkpoint_count"),
    ("checkpoint", dict(checkpoint_radius_min_frac=-0.1), "checkpoint_radius_min_frac"),
]


def _rng(n=1):
    return PerEnvSeededRNG(seeds=0, num_envs=n, device="cpu")


@pytest.mark.parametrize("owner,bad,match", TRACK_RULES,
                         ids=[f"{r[0]}-{r[2]}-{i}" for i, r in enumerate(TRACK_RULES)])
def test_track_generator_rules_fire_at_construction(owner, bad, match):
    spec = presets.track(generator=owner, num_envs=1, device="cpu", generator_params=bad)
    with pytest.raises(ValueError, match=match):
        TrackGenerator(spec, _rng())


@pytest.mark.parametrize("owner,bad,match", GATE_RULES,
                         ids=[f"{r[0]}-{r[2]}-{i}" for i, r in enumerate(GATE_RULES)])
def test_gate_generator_rules_fire_at_construction(owner, bad, match):
    spec = presets.gates(generator=owner, num_envs=1, device="cpu", generator_params=bad)
    with pytest.raises(ValueError, match=match):
        GateGenerator(spec, _rng())


def test_track_construct_from_tensors_field_shapes():
    import warp as wp
    wp.init()
    E, N = 4, 16
    track = Track(
        outer=wp.zeros(E * N, dtype=wp.vec3f, device="cpu"),
        center=wp.zeros(E * N, dtype=wp.vec3f, device="cpu"),
        inner=wp.zeros(E * N, dtype=wp.vec3f, device="cpu"),
        tangent=wp.zeros(E * N, dtype=wp.vec3f, device="cpu"),
        normal=wp.zeros(E * N, dtype=wp.vec3f, device="cpu"),
        arclen=wp.zeros(E * N, dtype=wp.float32, device="cpu"),
        length=wp.zeros(E, dtype=wp.float32, device="cpu"),
        valid=wp.zeros(E, dtype=wp.int32, device="cpu"),
        count=wp.zeros(E, dtype=wp.int32, device="cpu"),
        winding=wp.zeros(E, dtype=wp.float32, device="cpu"),
        truncated=wp.zeros(E, dtype=wp.int32, device="cpu"),
        generation=wp.zeros(E, dtype=wp.int32, device="cpu"),
        fail_mask=wp.zeros(E, dtype=wp.int32, device="cpu"),
        half_width=wp.zeros(E * N, dtype=wp.float32, device="cpu"),
        layout=Layout(E, N, "cpu"),
    )
    for arr in (track.outer, track.center, track.inner, track.tangent, track.normal):
        assert arr.shape == (E * N,)
        assert arr.dtype == wp.vec3f
    assert track.arclen.shape == (E * N,)
    assert track.arclen.dtype == wp.float32
    assert track.length.shape == (E,)
    assert track.length.dtype == wp.float32
    assert track.valid.shape == (E,)
    assert track.count.shape == (E,)


def test_relaxation_defaults_in_track_preset():
    spec = presets.track(num_envs=1, device="cpu")
    relax_stages = [s for s in spec.stages if s.kind == "relax"]
    assert len(relax_stages) == 1
    assert relax_stages[0].name == "xpbd"
    gen = TrackGenerator(spec, _rng())
    assert gen.program.params["relax"].params.relax_bend_relax == 1.5
    assert gen.program.params["relax"].params.relax_margin == 0.15


def test_types_module_has_no_intra_package_imports():
    import track_gen._types as t

    src = open(t.__file__).read()
    for forbidden in ("from .track_generator", "from .warp_pipeline",
                      "from .warp_relax", "from .rng_utils", "from .rng_kernels"):
        assert forbidden not in src, f"types.py must not contain '{forbidden}'"


def test_gate_preset_defaults_instantiate():
    spec = presets.gates(num_envs=1, device="cpu")
    assert spec.batch.max_gates == 32
    assert spec.stages[0].name == "bezier"
    assert spec.batch.on_invalid == "poison"
    assert spec.batch.device == "cpu"
    assert spec.batch.num_envs == 1


def test_gate_preset_validates_basic_bounds():
    with pytest.raises((ValueError, PlanError), match="num_envs"):
        GateGenerator(presets.gates(num_envs=0, device="cpu"))
    with pytest.raises(ValueError, match="unknown order 'spiral'"):
        GateGenerator(presets.gates(num_envs=1, device="cpu", order="spiral"))
    with pytest.raises(ValueError, match="gate_radius"):
        GateGenerator(presets.gates(num_envs=1, device="cpu", gate_radius=-1.0))
    with pytest.raises(ValueError, match="gate_width"):
        GateGenerator(presets.gates(num_envs=1, device="cpu", gate_width=-1.0))
    with pytest.raises(ValueError, match="min_gates"):
        GateGenerator(presets.gates(num_envs=1, device="cpu", min_gates=1))
    with pytest.raises(ValueError, match="max_gates"):
        GateGenerator(presets.gates(num_envs=1, device="cpu", min_gates=6, max_gates=5))


def test_track_and_gate_unknown_elevation_stage_rejected():
    with pytest.raises(ValueError, match="unknown elevation 'bogus'"):
        TrackGenerator(presets.track(device="cpu", num_envs=1, elevation="bogus"),
                       PerEnvSeededRNG(seeds=1, num_envs=1, device="cpu"))
    with pytest.raises(ValueError, match="unknown elevation 'bogus'"):
        GateGenerator(presets.gates(device="cpu", num_envs=1, elevation="bogus"))


def test_track_preset_validates_basic_bounds():
    with pytest.raises((ValueError, PlanError), match="num_envs"):
        TrackGenerator(presets.track(num_envs=0, device="cpu"))
    with pytest.raises(ValueError, match="half_width"):
        TrackGenerator(presets.track(num_envs=1, device="cpu", half_width=0.0, spacing=0.05))
    with pytest.raises(ValueError, match="spacing"):
        TrackGenerator(presets.track(num_envs=1, device="cpu", spacing=0.0))


def test_gate_sequence_construct_from_warp_arrays_and_clone():
    import warp as wp

    wp.init()
    E, G = 2, 8
    gates = GateSequence(
        position=wp.zeros(E * G, dtype=wp.vec3f, device="cpu"),
        tangent=wp.zeros(E * G, dtype=wp.vec3f, device="cpu"),
        forward=wp.zeros(E * G, dtype=wp.vec3f, device="cpu"),
        orientation=wp.zeros(E * G, dtype=wp.quatf, device="cpu"),
        half_size=wp.zeros(E * G, dtype=wp.float32, device="cpu"),
        left=wp.zeros(E * G, dtype=wp.vec3f, device="cpu"),
        right=wp.zeros(E * G, dtype=wp.vec3f, device="cpu"),
        valid=wp.zeros(E, dtype=wp.int32, device="cpu"),
        count=wp.zeros(E, dtype=wp.int32, device="cpu"),
        generation=wp.zeros(E, dtype=wp.int32, device="cpu"),
        fail_mask=wp.zeros(E, dtype=wp.int32, device="cpu"),
        layout=Layout(E, G, "cpu"),
    )
    assert gates.position.shape == (E * G,)
    assert gates.tangent.dtype == wp.vec3f
    assert gates.forward.dtype == wp.vec3f
    assert gates.orientation.dtype == wp.quatf
    assert gates.half_size.dtype == wp.float32
    assert not hasattr(gates, "normal")
    clone = gates.clone()
    assert clone is not gates
    assert clone.position.ptr != gates.position.ptr
    assert clone.forward.ptr != gates.forward.ptr
    assert clone.orientation.ptr != gates.orientation.ptr
    assert clone.half_size.ptr != gates.half_size.ptr
