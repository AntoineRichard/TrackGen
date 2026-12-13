"""Analytic gate shapes: signed-distance fields for the material of a gate.

A :class:`GateShape` carries two ``@wp.func`` class attributes, both in the gate-local
frame (``x`` forward/depth, ``y`` left, ``z`` up) with ``hs`` the opening half-size and
``prm`` the shape's parameters packed into a ``vec4f`` (:meth:`GateShape.packed`):

- ``sdf(p: vec3f, hs, prm) -> float``: signed distance to the gate material, negative
  inside it;
- ``opening(y, z, hs, prm) -> float``: 2-D signed distance to the opening, negative
  inside (what a vehicle can fly through).

Subclass it, set both attributes and override :meth:`~GateShape.params` to add a shape.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import warp as wp

from ..ops import funcs

__all__ = ["GateShape", "RoundFrame", "SquareFrame"]


@wp.func
def _square_sdf(p: wp.vec3f, hs: float, prm: wp.vec4f) -> float:
    border = prm[0]
    ring = funcs.op_subtract(funcs.sd_box2(p[1], p[2], hs + border, hs + border),
                             funcs.sd_box2(p[1], p[2], hs, hs))
    return funcs.sd_extrude(ring, p[0], 0.5 * prm[1])


@wp.func
def _square_opening(y: float, z: float, hs: float, prm: wp.vec4f) -> float:
    return wp.max(wp.abs(y), wp.abs(z)) - hs


@wp.func
def _round_sdf(p: wp.vec3f, hs: float, prm: wp.vec4f) -> float:
    half_border = 0.5 * prm[0]
    ring = wp.abs(funcs.sd_circle(p[1], p[2], hs + half_border)) - half_border
    return funcs.sd_extrude(ring, p[0], 0.5 * prm[1])


@wp.func
def _round_opening(y: float, z: float, hs: float, prm: wp.vec4f) -> float:
    return funcs.sd_circle(y, z, hs)


class GateShape:
    """Base class of gate shapes; see the module docstring for the ``sdf`` /
    ``opening`` contract. At most four parameters (they pack into a ``vec4f``)."""

    sdf: wp.Function
    opening: wp.Function

    def params(self) -> tuple[float, ...]:
        """The shape's numeric parameters (at most 4)."""
        return ()

    def validate(self) -> None:
        """Raise ``ValueError`` on bad parameter values."""

    def packed(self) -> wp.vec4f:
        """:meth:`params` zero-padded to a ``vec4f``; ``ValueError`` if more than 4 or
        any is not finite."""
        prm = tuple(float(v) for v in self.params())
        if len(prm) > 4:
            raise ValueError(f"a gate shape has at most 4 params, got {len(prm)}")
        if not all(math.isfinite(v) for v in prm):
            raise ValueError(f"gate shape params must be finite, got {prm}")
        return wp.vec4f(*prm, *([0.0] * (4 - len(prm))))


def _checked_shape(shape, consumer: str, member: str) -> tuple[wp.Function, wp.vec4f]:
    """Check ``shape`` for ``consumer`` and return ``(type(shape).<member>, packed)``.

    ``TypeError`` if ``shape`` is not a :class:`GateShape` or its ``member`` (``"sdf"``
    or ``"opening"``) is not a ``@wp.func``; ``ValueError`` (prefixed with
    ``consumer``) if :meth:`~GateShape.validate` or :meth:`~GateShape.packed` rejects
    its parameters."""
    if not isinstance(shape, GateShape):
        raise TypeError(f"{consumer}: shape must be a GateShape, got "
                        f"{type(shape).__name__}")
    func = getattr(type(shape), member, None)
    if not isinstance(func, wp.Function):
        raise TypeError(f"{consumer}: {type(shape).__name__}.{member} must be a "
                        f"@wp.func, got {type(func).__name__}")
    try:
        shape.validate()
        prm = shape.packed()
    except ValueError as exc:
        raise ValueError(f"{consumer}: invalid {type(shape).__name__}: {exc}") from exc
    return func, prm


def _validate_frame(shape) -> None:
    if not shape.border > 0.0:
        raise ValueError(f"border must be > 0, got {shape.border}")
    if not shape.depth > 0.0:
        raise ValueError(f"depth must be > 0, got {shape.depth}")


@dataclass(frozen=True)
class SquareFrame(GateShape):
    """Square frame: a ``border``-wide ring around the square opening, ``depth`` thick.

    ``gate_width=0.9`` with the default ``SquareFrame()`` is the standard 1.5 m racing
    gate; it needs a course ``scale`` that fits it (e.g. ``scale=6.0``), since at the
    default scale such gate courses come out invalid."""

    border: float = 0.3
    depth: float = 0.05
    sdf = _square_sdf
    opening = _square_opening

    def params(self) -> tuple[float, ...]:
        return (self.border, self.depth)

    def validate(self) -> None:
        _validate_frame(self)


@dataclass(frozen=True)
class RoundFrame(GateShape):
    """Round frame: an annulus of width ``border`` around the circular opening,
    ``depth`` thick."""

    border: float = 0.3
    depth: float = 0.05
    sdf = _round_sdf
    opening = _round_opening

    def params(self) -> tuple[float, ...]:
        return (self.border, self.depth)

    def validate(self) -> None:
        _validate_frame(self)
