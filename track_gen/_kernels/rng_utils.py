"""Per-environment seed container backed by NVIDIA Warp."""

from __future__ import annotations

import numpy as np
import warp as wp

from ..exec.context import LaunchContext


@wp.kernel
def _set_seeds_k(
    seeds: wp.array(dtype=wp.int32),
    out_seeds: wp.array(dtype=wp.int32),
    ids: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    out_seeds[ids[i]] = seeds[i]


class PerEnvSeededRNG:
    """Per-environment integer seed container backed by an ``int32`` Warp array.

    Each of the ``num_envs`` environments owns an independent integer seed read by
    track and gate generators.  A scalar ``seeds`` int expands to
    ``seed + arange(num_envs)`` (diversity expansion) so that every environment
    starts from a distinct seed; passing a ``wp.array`` of ``int32`` binds the
    caller's array directly without copying.
    """

    def __init__(self, seeds: int | wp.array, num_envs: int, device: str):
        """Initialize the per-environment seed container.

        Args:
            seeds: Per-env seeds. An int scalar expands to distinct per-env seeds
                ``seed + arange(num_envs)``; a ``wp.array`` of ``int32`` is bound
                in place without copying.
            num_envs: The number of environments.
            device: Target Warp device string (e.g. ``"cpu"`` or ``"cuda:0"``).
        """
        self._device = device
        self._num_envs = num_envs

        if isinstance(seeds, int):
            self._seeds = wp.array(
                seeds + np.arange(num_envs), dtype=wp.int32, device=device
            )
        else:
            self._seeds = seeds

        self._ALL_INDICES = wp.array(
            np.arange(num_envs), dtype=wp.int32, device=device
        )

    @property
    def seeds_warp(self) -> wp.array:
        """The ``[num_envs]`` ``int32`` Warp array of per-environment base seeds."""
        return self._seeds

    @property
    def num_envs(self) -> int:
        """Number of environments owned by this seed container."""
        return self._num_envs

    @property
    def device(self) -> str:
        """Target Warp device string."""
        return self._device

    def _ctx(self, stream, ctx) -> LaunchContext:
        if ctx is not None:
            if stream is not None:
                raise TypeError("pass either stream= or ctx=, not both")
            return ctx
        return LaunchContext.for_call(self._device, stream)

    def set_seeds_warp(
        self,
        seeds: wp.array,
        ids: wp.array | None,
        stream=None,
        ctx=None,
    ) -> None:
        """Write new per-environment seeds into :attr:`seeds_warp` in place.

        Single allocation-free, host-sync-free, graph-capturable launch on the
        resolved stream or :class:`~track_gen.exec.LaunchContext`.

        Args:
            seeds: ``int32`` Warp array of new seeds (length ``num_envs`` when
                ``ids`` is ``None``, or ``len(ids)`` for a partial update).
            ids: Optional ``int32`` Warp array of environment indices to update;
                ``None`` updates all environments.
            stream: Optional ``wp.Stream`` or ``"torch"`` stream selector.
            ctx: Optional :class:`~track_gen.exec.LaunchContext` (mutually
                exclusive with ``stream``).
        """
        ctx = self._ctx(stream, ctx)
        if ids is None:
            ids = self._ALL_INDICES
        ctx.launch(_set_seeds_k, len(seeds), [seeds, self._seeds, ids])
