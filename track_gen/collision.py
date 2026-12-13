"""Public collision-query API: box-vs-track out-of-bounds checks.

``CollisionChecker`` answers, for batches of oriented boxes against a batch of
generated tracks, whether each box has left the drivable band — with full
contact info (:class:`BoxContact`): OOB flag, signed clearance, nearest
boundary point, inward normal, and boundary id. It has two Warp backends:

- ``method="segments"`` (default): exact, zero precompute; reads the bound
  ``Track`` buffers directly (fresh after every ``generate()``).
- ``method="sdf"``: bakes per-env signed-distance grids; a query takes the
  exact minimum of the interpolated field over the box outline, at a cost
  that grows with the grid cells the outline crosses. Approximate within one
  grid cell near boundaries; requires ``bake()`` after each ``generate()``.
  Memory ~ ``E * sdf_resolution**2 * 5`` bytes.

``DiscChecker`` is a sibling checker in this module, not a third backend of
``CollisionChecker``: it answers the same oriented-box query against disc
obstacles instead of a track (gate posts, physical cones, point props).

``GateSDFChecker`` tests a sphere agent against the material of 3D gates whose shape is
an analytic signed-distance field (:class:`GateShape`: the built-in :class:`SquareFrame`
and :class:`RoundFrame`, or a subclass with its own ``@wp.func`` ``sdf``), over a window
of gates around the current target; its :class:`GateContact` carries the hit flag,
penetration depth, signed clearance, push-out normal and nearest gate.

This module is the template for future query utilities: each gets its own
public sibling module (flat namespace, no grab-bag ``utils``).
"""
from ._src.collision import BoxContact, CollisionChecker
from ._src.collision_discs import DiscChecker, DiscContact
from ._src.collision_gate_sdf import GateContact, GateSDFChecker
from ._src.gate_shapes import GateShape, RoundFrame, SquareFrame

__all__ = ["BoxContact", "CollisionChecker", "DiscChecker", "DiscContact", "GateContact",
           "GateSDFChecker", "GateShape", "RoundFrame", "SquareFrame"]
