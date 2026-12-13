"""The finished Repulsive band must always pass its analytic barrier check."""
from __future__ import annotations

import dataclasses

import pytest

from track_gen.pipeline import StageRef, build, presets
from track_gen.pipeline.planner import PlanError


_KW = dict(repulsive_stages=(16,), repulsive_settle_iters=1,
           repulsive_grow_mult_min=1.0, repulsive_grow_mult_max=1.01)


def _spec(generator="repulsive"):
    return presets.track(generator=generator, num_envs=1, device="cpu", n_max=512, num_points=16,
                         generator_params=_KW if generator == "repulsive" else None,
                         half_width=0.1)


def test_repulsive_barrier_channel_is_declared_and_private():
    program = build(_spec(), prepare=False)
    assert "gen.repulsive.barriers" in program.channels
    assert program.fail_bits["repulsive_disc"] == 8
    assert program.fail_bits["repulsive_wall"] == 9
    assert not program.result.attributes


def test_other_generators_have_no_repulsive_barrier_channel_or_fail_bits():
    program = build(_spec("bezier"), prepare=False)
    assert "gen.repulsive.barriers" not in program.channels
    assert "repulsive_disc" not in program.fail_bits
    assert "repulsive_wall" not in program.fail_bits


def test_repulsive_rejects_geometry_changes_after_final_barrier_check():
    spec = _spec()
    spec = dataclasses.replace(spec, stages=(*spec.stages, StageRef("relax", "xpbd", id="late_relax")))
    with pytest.raises(PlanError, match=r"geometry changes after .*post_validity\.repulsive_barriers"):
        build(spec, prepare=False)


def test_repulsive_cannot_omit_final_barrier_check():
    spec = _spec()
    no_post = dataclasses.replace(
        spec, stages=tuple(s for s in spec.stages if s.kind != "post_validity"))
    with pytest.raises(PlanError, match=r"requires post_validity\.repulsive_barriers"):
        build(no_post, prepare=False)
    no_validity = dataclasses.replace(
        spec, stages=tuple(s for s in spec.stages if s.kind != "validity"))
    with pytest.raises(PlanError, match=r"reads '(track\.valid|valid\.fail)'"):
        build(no_validity, prepare=False)


@pytest.mark.parametrize("policy", ["keep", "poison"])
def test_finished_band_wall_failure_uses_existing_commit_policy(policy):
    import numpy as np

    spec = _spec()
    spec = spec.replace("width", StageRef("width", "constant", params={"half_width": 10.0}))
    spec = dataclasses.replace(spec, batch=dataclasses.replace(spec.batch, on_invalid=policy))
    program = build(spec)
    out = program.run()
    assert out.fail_mask.numpy()[0] & (1 << program.fail_bits["repulsive_wall"])
    assert out.valid.numpy()[0] == 0
    if policy == "poison":
        assert out.count.numpy()[0] == 0
        assert np.isnan(out.center.numpy()).all()
    else:
        assert out.count.numpy()[0] >= 3
        assert np.isfinite(out.center.numpy()[:out.count.numpy()[0]]).all()


def test_repulsive_barrier_check_is_capture_safe_and_zero_mask_preserves_output():
    import numpy as np
    import warp as wp

    from track_gen.testing import hot_path_guard

    program = build(_spec())
    with hot_path_guard():
        program.run()
    fields = ("outer", "center", "inner", "count", "valid", "fail_mask", "generation")
    ref = {name: getattr(program.result, name).numpy().tobytes() for name in fields}
    with wp.ScopedCapture(device="cpu") as capture:
        program.run()
    wp.capture_launch(capture.graph)
    assert {name: getattr(program.result, name).numpy().tobytes() for name in fields} == ref
    mask = wp.array(np.zeros(1, np.int32), dtype=wp.int32, device="cpu")
    program.run(advance=True, mask=mask)
    assert {name: getattr(program.result, name).numpy().tobytes() for name in fields} == ref


def test_repulsive_solver_receives_constant_finished_width_reservation():
    program = build(_spec(), prepare=False)
    builder = program._binding.pipeline_spec._built.builder
    assert builder._plan_hint("constant_half_width", 0.0) == 0.1


def test_repulsive_validity_binds_caller_owned_view_without_touching_neighbors():
    from track_gen.results import Layout, Track
    from tests._results_helpers import outside_is_poison, poisoned
    from track_gen.testing.capture import result_arrays

    spec = _spec()
    storage = poisoned(Track.alloc(Layout(3, spec.batch.n_max, "cpu")))
    out = storage.view(1, 2)
    program = build(spec, out=out)
    assert program.result is out
    program.run()
    for name, arr in result_arrays(storage).items():
        assert outside_is_poison(arr, 1, 2, spec.batch.n_max,
                                 per_point=name in ("outer", "center", "inner", "tangent", "normal", "arclen", "half_width"))


def test_repulsive_barrier_failure_preserves_unselected_rows():
    import numpy as np
    import warp as wp
    from track_gen.testing.capture import result_arrays

    spec = _spec()
    spec = dataclasses.replace(spec, batch=dataclasses.replace(spec.batch, num_envs=2))
    program = build(spec)
    before = {name: arr.numpy().reshape(2, -1)[0].tobytes()
              for name, arr in result_arrays(program.result).items()}
    mask = wp.array(np.array([0, 1], np.int32), dtype=wp.int32, device="cpu")
    program.run(advance=True, mask=mask)
    after = {name: arr.numpy().reshape(2, -1)[0].tobytes()
             for name, arr in result_arrays(program.result).items()}
    assert after == before
    assert program.result.generation.numpy().tolist() == [0, 1]


def test_repulsive_lift_cannot_export_geometry_other_than_the_checked_band():
    spec = _spec()
    spec = spec.replace("lift", StageRef("lift", "flat", ports={"outer": "cl.normal2"}))
    with pytest.raises(PlanError, match=r"lift must export the final checked band\.outer2"):
        build(spec, prepare=False)


def test_repulsive_gate_pipeline_runs_without_post_validity():
    spec = presets.gates(generator="repulsive", num_envs=1, device="cpu", max_gates=16,
                         num_points=16, generator_params=_KW)
    assert not any(s.kind == "post_validity" for s in spec.stages)
    program = build(spec)
    out = program.run()
    assert out.count.shape == (1,)


def test_repulsive_post_validity_rejects_port_rewiring_and_private_channel_spoofing():
    import warp as wp
    from track_gen.plugin import NoParams, Stage, registry

    spec = _spec()
    rewired = spec.replace(
        "post_validity",
        StageRef("post_validity", "repulsive_barriers", ports={"outer": "cl.normal2"}),
    )
    with pytest.raises(PlanError, match=r"must read the final band\.outer2 through port 'outer'"):
        build(rewired, prepare=False)

    class _SpoofValidity(Stage):
        kind = "validity"
        name = "test.spoof_barriers"
        Params = NoParams
        reads = {"fail": "valid.fail", "count": "cl.count"}
        writes = {"fail": "valid.fail"}

        def build(self, b, p):
            b.read("fail")
            b.write("fail", wp.int32)
            return lambda ctx: None

    with registry.scoped() as reg:
        reg.add(_SpoofValidity)
        spoofed = dataclasses.replace(
            spec,
            stages=(
                *spec.stages[:-2],
                StageRef("validity", "test.spoof_barriers", id="spoof",
                         ports={"count": "gen.repulsive.barriers"}),
                *spec.stages[-2:],
            ),
        )
        with pytest.raises(PlanError, match=r"gen\.repulsive\.barriers"):
            build(spoofed, prepare=False)


def test_repulsive_post_validity_preserves_plugin_bits_and_exports_valid_directly():
    import warp as wp
    from track_gen.plugin import NoParams, Stage, registry

    # 1. Direct export: post_validity.repulsive_barriers is the final writer of both
    #    track.valid and valid.fail, so Track.valid binds directly with no derive launch.
    program = build(_spec())
    assert program.channels["track.valid"][-1] == "post_validity"
    assert program.channels["valid.fail"][-1] == "post_validity"
    assert program._commit.derive_valid is False

    # 2. Intermediate plugin validity check: bit 10 set before post_validity must be
    #    preserved in fail_mask AND drive valid == 0.
    @wp.kernel
    def _set_bit_k(fail_in: wp.array(dtype=wp.int32),
                   fail_out: wp.array(dtype=wp.int32), bit: int):
        e = wp.tid()
        fail_out[e] = fail_in[e] | (1 << bit)

    class _AlwaysFailBit(Stage):
        kind = "validity"
        name = "test.always_fail_bit"
        Params = NoParams
        reads = {"fail": "valid.fail"}
        writes = {"fail": "valid.fail"}

        def build(self, b, p):
            fin = b.read("fail")
            fout = b.write("fail", wp.int32)
            bit = b.fail_bit("test_plugin_fail")
            n = int(b.layout.num_envs)
            return lambda ctx: ctx.launch(_set_bit_k, n, [fin, fout, bit])

    with registry.scoped() as reg:
        reg.add(_AlwaysFailBit)
        spec = presets.track(
            generator="repulsive", num_envs=1, device="cpu", n_max=512, num_points=16,
            generator_params=_KW, half_width=0.1,
            checks=("default", "test.always_fail_bit"),
        )
        prog = build(spec)
        out = prog.run()
        bit = prog.fail_bits["test_plugin_fail"]
        assert int(out.fail_mask.numpy()[0]) & (1 << bit)
        assert int(out.valid.numpy()[0]) == 0


def test_rewiring_valid_or_fail_on_post_validity_is_rejected():
    """Critical regression: rewiring ``valid`` or ``fail`` on
    ``post_validity.repulsive_barriers`` must be rejected by the planner so the
    finished-road barrier check can never be bypassed."""
    spec = presets.track(
        generator="repulsive", num_envs=1, device="cpu", n_max=512, num_points=16,
        generator_params=_KW, half_width=0.1,
    )
    for bad_ports in (
        {"valid": "gen.valid"},
        {"fail": "cl.truncated"},
        {"valid": "gen.valid", "fail": "cl.truncated"},
    ):
        rewired = dataclasses.replace(
            spec,
            stages=tuple(
                dataclasses.replace(s, ports=bad_ports) if s.kind == "post_validity" else s
                for s in spec.stages
            ),
        )
        with pytest.raises(PlanError, match="post_validity|rewired|port"):
            build(rewired, prepare=False)


def test_third_party_stage_cannot_declare_private_builtin_hooks():
    """Third-party stages must be rejected at registration if they declare any private
    built-in hook (``_private_channels``, ``_required_post_validity``, or
    ``_post_validity_contract``)."""
    import warp as wp
    from track_gen.plugin import NoParams, Stage, registry
    from track_gen.plugin.stage import _PostValidityContract

    class _BadPrivateChan(Stage):
        kind = "generator"
        name = "test.bad_private_chan"
        Params = NoParams
        writes = {"xy": "raw.xy"}
        _private_channels = {"gen.test.secret": (wp.float32, "env")}

        def build(self, b, p):
            return lambda ctx: None

    class _BadReqPostVal(Stage):
        kind = "generator"
        name = "test.bad_req_pv"
        Params = NoParams
        writes = {"xy": "raw.xy"}
        _required_post_validity = (("post_validity", "repulsive_barriers"),)

        def build(self, b, p):
            return lambda ctx: None

    class _BadContract(Stage):
        kind = "validity"
        name = "test.bad_contract"
        Params = NoParams
        reads = {"fail": "valid.fail"}
        writes = {"fail": "valid.fail"}
        _post_validity_contract = _PostValidityContract(required_channel="gen.x")

        def build(self, b, p):
            return lambda ctx: None

    with registry.scoped() as reg:
        for cls in (_BadPrivateChan, _BadReqPostVal, _BadContract):
            with pytest.raises(ValueError, match="reserved for TrackGen's built-in stages"):
                reg.add(cls)


