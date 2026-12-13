"""Batch layout dataclass and pure formatting helpers (Layer 0).

Zero imports from any other ``track_gen`` subpackage.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass

import warp as wp

__all__ = ["Layout", "_canonical_device", "_dtype_name", "_fmt_layout", "_layout_key"]


@dataclass(frozen=True)
class Layout:
    """The shape of a batch: the envs, the per-env row capacity, the device and the
    topology. Handed to :meth:`Params.validate <track_gen.plugin.Params.validate>`,
    :meth:`Stage.capacity <track_gen.plugin.Stage.capacity>` and the
    :class:`~track_gen.plugin.StageBuilder`, and carried by every result
    (``Track.layout``, ``GateSequence.layout``, ``Centerline.layout``).

    ``track_gen.results.Layout``, ``track_gen.Layout`` and
    ``track_gen.plugin.Layout`` are this class.

    Attributes:
        num_envs: ``E`` (an int ``>= 1``; numpy integers are accepted).
        stride: The per-env row capacity (an int ``>= 1``): ``N_max`` for a ``Track``
            (and a track stage), ``max_gates`` for a ``GateSequence`` (and a gate
            stage), and for a ``Centerline`` its own capacity (``max_gates *
            samples_per_gate`` for a gates-mode ``Course``'s
            ``CourseLine.centerline``). A channel's own row stride is
            :meth:`StageBuilder.stride_of <track_gen.plugin.StageBuilder.stride_of>`.
        device: The device string, stored AS GIVEN (``"cuda"`` stays ``"cuda"``). The
            layouts TrackGen makes (the planner, ``alloc``, ``view``, an inferred one)
            store the canonical ``str(wp.get_device(d))`` (``"cuda:0"``), so ``==``
            holds between them; the library's own checks compare the canonical device,
            so a hand-set ``Layout(E, S, "cuda")`` matches ``"cuda:0"``.
        closed: Whether the loops are closed. Only ``True`` is supported in 0.x (a
            ``BatchSpec(closed=False)`` is refused by the planner, a source with
            ``closed=False`` by every utility).

    Raises:
        TypeError: a non-integer (or bool) ``num_envs`` / ``stride``, a non-str
            ``device``, a non-bool ``closed``.
        ValueError: ``num_envs < 1`` or ``stride < 1``.
    """

    num_envs: int
    stride: int
    device: str
    closed: bool = True

    def __post_init__(self) -> None:
        for name in ("num_envs", "stride"):
            v = getattr(self, name)
            if isinstance(v, bool):
                raise TypeError(f"Layout.{name} must be an int, got {v!r}")
            try:
                iv = operator.index(v)
            except TypeError:
                raise TypeError(f"Layout.{name} must be an int, got "
                                f"{type(v).__name__}") from None
            if iv < 1:
                raise ValueError(f"Layout.{name} must be >= 1, got {iv}")
            object.__setattr__(self, name, int(iv))
        if not isinstance(self.device, str):
            raise TypeError(f"Layout.device must be a device string, got "
                            f"{type(self.device).__name__}")
        if not isinstance(self.closed, bool):
            raise TypeError(f"Layout.closed must be a bool, got {self.closed!r}")


def _canonical_device(device: str) -> str:
    return str(wp.get_device(device))


def _layout_key(layout: Layout) -> tuple:
    """The library's comparison key of a layout: the canonical device (evaluated now)."""
    return (int(layout.num_envs), int(layout.stride), _canonical_device(layout.device),
            bool(layout.closed))


def _fmt_layout(layout: Layout) -> str:
    return (f"Layout({layout.num_envs}, {layout.stride}, {layout.device!r}, "
            f"{layout.closed})")


def _dtype_name(dtype) -> str:
    return getattr(dtype, "__name__", str(dtype))
