"""The validity border self_intersections check is OPTIONAL and default-OFF.

The optional segment-crossing check adds no rejections for the seeded batch below.
This regression fixture does not establish equivalence with sampled thickness checks
for arbitrary geometry.
"""
import dataclasses

import pytest
import torch

pytest.importorskip("warp")
import warp as wp  # noqa: E402
wp.init()

from tests._warp_compare import to_t  # noqa: E402
from track_gen import presets  # noqa: E402
from track_gen.stages.params import ValidityParams  # noqa: E402
from track_gen._facades.track_generator import TrackGenerator  # noqa: E402
from track_gen._kernels.rng_utils import PerEnvSeededRNG  # noqa: E402

from tests.conftest import DEVS  # noqa: E402


def test_validity_border_check_defaults_off():
    assert ValidityParams().validity_border_check is False


@pytest.mark.parametrize("dev", DEVS)
def test_border_check_preserves_validity_for_this_seeded_batch(dev):
    E = 512
    spec = presets.track(num_envs=E, num_points=256, half_width=0.5, scale=10.0,
                         spacing=0.30, n_max=384, device=dev)
    spec_on = presets.track(num_envs=E, num_points=256, half_width=0.5, scale=10.0,
                            spacing=0.30, n_max=384, device=dev,
                            checks=(("default", {"validity_border_check": True}),))

    rng_off = PerEnvSeededRNG(seeds=42, num_envs=E, device=dev)
    rng_on = PerEnvSeededRNG(seeds=42, num_envs=E, device=dev)

    # Track.valid is wp.array; convert to tensor for comparison.
    v_off = to_t(TrackGenerator(spec, rng_off).generate(E).valid)
    v_on = to_t(TrackGenerator(spec_on, rng_on).generate(E).valid)

    # This seeded batch has no extra border-crossing rejections.
    assert torch.equal(v_off, v_on)
