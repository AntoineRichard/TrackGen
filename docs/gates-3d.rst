3D gate courses
================

Add altitude to ordered XY gates, then choose whether their planes stay upright or
follow the 3D flight direction. The opening, orientation and collision geometry are
three-dimensional even when the course is flat.

.. figure:: assets/racing/controls-gate-frames.png
   :alt: One sloped gate with yaw-only upright and full-tangent pitched frames,
         showing local forward, left and up axes and the shared route tangent.

   One actual gate from seed 5, epoch 0, env 0, with the same position, tangent and
   width in both modes. Orange is the physical plane normal. Blue outlines the square
   opening; it does not depict a configured frame thickness. The left-right axis
   stays horizontal in these roll-free frames; full-tangent pitches the plane/up axis.

Try it
------

.. code-block:: python

   import numpy as np
   from track_gen import GateGenerator
   from track_gen.pipeline import presets

   E = 4
   gen = GateGenerator(presets.gates(
       num_envs=E, device="cpu", generator="polar", gate_width=0.1,
       gate_align="full_tangent",
       elevation=("noise", {"z_min": -0.3, "z_max": 0.3,
                            "z_noise_amplitude": 0.2}),
   ), seeds=5)
   gates = gen.generate()
   count = gates.count.numpy()
   valid = gates.valid.numpy() != 0
   position = gates.position.numpy().reshape(E, gen.max_gates, 3)

.. snippet: after

   assert valid.any()
   assert all(np.isfinite(position[e, :count[e]]).all() for e in range(E) if valid[e])

Altitude at gates
-----------------

The built-in pipeline runs anchors → order → optional extent normalization → XY sphere
separation → altitude → lift → tangents → frames → validity. Elevation is applied after
the centers have moved; it does not repair XY spacing or projected bar crossings.
A native gate generator that provides Z or tangent omits the corresponding computation
(:ref:`pipeline-provides`).

The :doc:`road elevation guide </tracks-25d>` shows all four profiles and their live
controls, defaults, units and clipping windows. The difference for gates is where the
knots lie:

.. list-table:: Gate altitude profiles
   :header-rows: 1
   :widths: 22 78

   * - Profile
     - Behavior on native gates or gate-level elevation
   * - ``flat`` (default)
     - Every gate has static ``z_base=0`` by default. The preset's ``z_base`` fills
       ``elevation.flat`` (a road uses its flat lift instead).
   * - ``uniform``
     - Every real gate draws an independent height in dynamic ``[z_min,z_max]``.
   * - ``random_walk``
     - Gates are the walk knots. Bridge closure and bounds shape the result;
       dynamic ``z_max_step`` scales increments by XY chord distance.
   * - ``noise``
     - Periodic harmonic altitude evaluated at gate XY-arclength fractions;
       static harmonic count, dynamic amplitude and bounds.

There is no ``z_control_points`` field in ``GateGenConfig``. Gate-level
uniform/random-walk stages use the gates themselves as knots; the shared stage
Params' knot-count field does not change that. Centerline-level elevation instead
uses the track interpolation model and its knot count.

``z_min <= z_max`` and a nonzero window are needed for varying altitude. Native gate
``size`` changes XY coordinates while leaving Z, width and radius absolute. A positive
static ``z_valid_grade`` checks realized ``abs(dz)/XY chord distance`` between every
adjacent gate, including closure; ``0`` disables it. It is an acceptance check, not
a guarantee supplied by ``z_max_step``.

.. figure:: assets/racing/controls-gate-elevation.png
   :alt: Flat, uniform, random-walk and noise altitudes at twelve actual polar
         gates, with gate markers and straight route chords.

   All four gate-level profiles on identical XY centers, seed 5, epoch 0, env 0.
   Uniform and random walk make their decisions at the gates themselves, whereas
   the road profiles interpolate a separate knot model. Straight lines join
   gate heights; they do not depict the runtime Catmull-Rom spline.

.. _gates-3d-stations:

Gates on an elevated centerline
-------------------------------

.. figure:: assets/racing/controls-stations-3d.png
   :alt: Equal XY versus equal 3D stations on one elevated polar centerline,
         shown in plan and altitude against XY arclength with numbered gates.

   ``elevation_on="centerline"`` is fixed in both panels. Equal 3D stations move closer
   in XY on steeper portions, because altitude contributes to distance. Radius is zero
   here to keep the subsequent gate solve from moving stations. Seed 5, epoch 0, env 0.

.. code-block:: python

   station_spec = presets.gates(
       num_envs=E, device="cpu", generator="bezier",
       source="relaxed_stations", gates=12,
       elevation=("noise", {"z_min": -0.3, "z_max": 0.3,
                            "z_noise_amplitude": 0.2}),
       spacing_metric="xyz", elevation_on="centerline",
       gate_radius=0, gate_width=0.1,
   )
   stations = GateGenerator(station_spec, seeds=5).generate()

.. snippet: after

   ok = stations.valid.numpy() != 0
   assert ok.any() and (stations.count.numpy()[ok] == 12).all()

``spacing_metric="xy"`` (default) measures centerline plan-view arclength;
``"xyz"`` measures its 3D polyline arclength before gates are placed. The metric and
altitude placement are separate controls. ``elevation_on=None`` defaults to
``"gates"`` for XY and ``"centerline"`` for XYZ on relaxed stations. Switching the
metric with that default can therefore also change **where altitude is drawn**.
For a meaningful comparison, explicitly keep centerline elevation in both pipelines.

The loop must have altitude before XYZ stations are placed: a generator may provide
``raw.z``, or a non-flat elevation can run on ``source="relaxed_stations"`` before
stations. That Z is carried by index to the gates, with no gate-level elevation.
Later sphere separation can move stations away from equal arc spacing; set
``gate_radius=0`` if exact station positions must remain untouched.

Unsupported combinations raise ``ValueError``:

- XYZ spacing with native anchors or a loop lacking Z;
- centerline elevation with raw ``source="stations"``;
- XYZ spacing with gate-level elevation when the generator supplies no loop Z;
- explicit ``elevation_on`` when the generator already supplies Z;
- an order other than ``raw`` when Z is carried from the loop by index.

See :ref:`pipeline-stations-xyz` for plugin/provider details. Exported channels of an
elevation moved onto the centerline are not exported as gate attributes; stations
carry the generator's attributes. Gate-level altitude tables stay XY-based because
they are used to compute Z itself.

Gate alignment and opening
--------------------------

``gate_align="yaw_only"`` (default, static) projects the route tangent onto XY and
makes an upright, roll-free plane. ``"full_tangent"`` uses the full 3D tangent as
the plane normal, pitching the plane to face the actual route. Near-vertical or
degenerate directions use a deterministic horizontal fallback, counted in
``gen.frame_fallbacks``. The default frame has local x forward, y left, z up.
A posed provider may additionally supply roll and per-gate half-size.

``gate_width`` is the full square-opening width; ``half_size=.5*gate_width``.
``left`` and ``right`` are its center-height lateral endpoints, not the four corners.
Get a corner as ``position ± half_size*left_axis ± half_size*up_axis``, rotating local
y and z by ``orientation``. Point gates (width zero) have no traversable opening.
See :ref:`gate-width-per-env` for live width and native-gate size routing.

.. _gates-3d-runtime:

Use the frames in a simulator
-----------------------------

``Course.gates`` supplies checkpoints, progress, a closed 3D ``CourseLine`` and an
optional collision backend (:doc:`/tutorials/gate-sequences`). A gate pass uses swept
motion against the **pose forward plane**, bounded laterally and vertically by the
opening. A yaw-only gate is crossed where its upright plane stands, even when the
route tangent slopes.

``res.frame`` localizes on a periodic Catmull-Rom spline through the gate centers.
It reports true sampled 3D arclength ``s``, lateral offset ``n`` (positive right),
vertical offset ``n_up`` in its roll-free frame and the nearest segment. The spline
samples use uniform parameter steps per gate segment, not constant arclength.
Validity checks the anchors, not how far that interpolating spline bows between them.
Invalid envs have a NaN frame and segment ``-1`` (:ref:`utilities-invalid-envs`).

Two collision models are available:

- ``collision=<positive post radius>`` checks endpoint discs against an oriented XY
  agent box. This is a projected post model, independent of altitude.
- ``collision=tools.GateCollision(shape, radius)`` checks an agent sphere against the
  3D solid of a gate shape such as ``SquareFrame()``, and counts a gate pass only through
  that shape's opening. The opening/pose comes from the gates, while the border and depth
  come from the shape (:ref:`gates-3d-collision`).

A course selects one backend, or ``None`` for progress only. See
:doc:`/utilities/collision` for geometry and distance semantics.

.. _gates-3d-collision:

Gate collision (SDF shapes)
---------------------------

.. figure:: assets/racing/geometry-obstacles.svg
   :alt: Three panels. On the left, planar discs against box footprints (no hit, a
         grazing hit, a penetrating hit). Then front views of a square and a round gate
         frame with a 0.9 opening and a 0.3 border: probe spheres show a clear centre,
         hits on the inner edge and the outer edge with push-out normals, and a corner
         probe that hits the square frame but clears the round one.

   Left: the planar disc model from :doc:`/utilities/collision`, for comparison. Right:
   ``SquareFrame`` and ``RoundFrame`` seen from the front, drawn from the shapes
   themselves. Spheres are green when clear and red on a hit; the arrow is the contact
   ``normal`` (the push-out direction) and ``d`` is the signed clearance
   ``distance``. Rendered by ``viz/render_collision_guide.py``.

A gate is described by an analytic 3D **signed distance function** (SDF) in the gate's
local frame (x forward, y left, z up), negative inside the material. The library ships
``SquareFrame(border=0.3, depth=0.05)`` and ``RoundFrame(border=0.3, depth=0.05)``: a
ring of width ``border`` around the opening, ``depth`` thick along the forward axis.
The opening itself follows each gate's ``half_size``. A standard racing gate is 1.5 m
outer with a 0.3 m border, which is ``gate_width=0.9`` with the default
``SquareFrame()``. A shape is one object per collision component: one set of border and
depth values for every gate in the batch.

.. code-block:: python

   import numpy as np
   import warp as wp
   from track_gen import tools
   from track_gen.collision import RoundFrame, SquareFrame
   from track_gen.course import Course
   from track_gen.pipeline import presets

   E, device = 4, "cpu"
   course = Course.gates(
       presets.gates(num_envs=E, device=device, generator="polar", gate_width=0.9,
                     scale=6.0),
       collision=tools.GateCollision(SquareFrame(), 0.1), seeds=5)
   position = wp.zeros(E, dtype=wp.vec3f, device=device)
   course.bind(position=position)
   res = course.step()
   valid = res.valid.numpy() != 0
   hit = np.where(valid, res.contacts.hit.numpy(), 0)

.. snippet: after

   # Every valid env reports its nearest gate; the start point clears the frames.
   assert valid.any() and (res.contacts.gate.numpy()[valid] >= 0).all()
   assert (res.contacts.distance.numpy()[valid] > 0).all() and not hit.any()

The ``scale`` matters: a 0.9 m gate with a 0.3 m border needs a course large enough for
the gate spacing and validity checks, and at the default course scale no env of this
example is valid.

``res.contacts`` is a :class:`~track_gen.collision.GateContact`, preallocated and
overwritten in place by each step:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Field
     - Meaning
   * - ``hit``
     - ``[E]`` ``int32``: 1 if the agent sphere penetrates the material of a gate in the
       window (``distance < 0``).
   * - ``depth``
     - ``[E]`` ``float32``: ``max(0, -distance)``.
   * - ``distance``
     - ``[E]`` ``float32``: the signed clearance of the sphere surface to the nearest
       gate (positive is clear). Useful for reward shaping.
   * - ``normal``
     - ``[E]`` ``vec3f``: the world-frame unit SDF gradient at the nearest gate, pointing
       away from the material (the push-out direction). Zero when no gate is checkable,
       and zero on a shape's medial surface, where the push-out direction is ambiguous.
   * - ``gate``
     - ``[E]`` ``int32``: the index of the nearest gate, or ``-1``.

The checker scans a fixed window of gates starting one gate before ``next_checkpoint``
(``window=4``), not the whole course. Invalid environments report ``hit = 0`` and no
gate. The agent is a sphere, and ``radius`` is its radius.

**Passes follow the shape.** A gate pass counts only when the crossing point lies
inside *that shape's* opening, so a round gate's opening is round: a crossing inside
the square opening's corner but outside the disc of a ``RoundFrame`` scores no pass, and
with the default border (any border of at least ``0.414 * hs``) it lands on the ring,
so it scores a hit: there is no pass-plus-hit double count from that point.
``Course.gates(collision=tools.GateCollision(...))`` and ``CourseConfig(gate_shape=...)``
give the shape to the progress component for you.
The test stays a centre-point test: a drone that clips the frame while its centre is
inside the opening scores both a pass and a hit. On a hand-composed course pass
``shape=`` to both components yourself (``tools.Progress(shape=shape)``,
``ProgressTracker(..., shape=shape)``); a mismatch is not checked. ``shape=`` on
progress is meant for gate checkpoints: track cross-sections have no opening shape.

.. code-block:: python

   round_course = Course.gates(
       presets.gates(num_envs=E, device=device, generator="polar", gate_width=0.9,
                     scale=6.0),
       collision=tools.GateCollision(RoundFrame(), 0.1), seeds=5)

**Your own shape.** A shape is a small object with two Warp functions and up to four
floats. ``sdf(p, hs, prm)`` is the signed distance to the solid at the gate-local point
``p`` (``hs`` is the gate's ``half_size``, ``prm`` the packed parameters).
``opening(y, z, hs, prm)`` is the signed 2D distance in the gate plane, negative inside
the opening, and drives pass detection. The building blocks live in
:mod:`track_gen.ops.funcs`: ``sd_box``, ``sd_box2``, ``sd_circle``, ``sd_extrude``,
``op_union``, ``op_subtract`` and ``op_intersect``. This frame surrounds a tall opening,
twice as high as it is wide:

.. code-block:: python

   from dataclasses import dataclass

   from track_gen.collision import GateSDFChecker, GateShape
   from track_gen.ops import funcs


   @wp.func
   def tall_sdf(p: wp.vec3f, hs: float, prm: wp.vec4f) -> float:
       b = prm[0]
       ring = funcs.op_subtract(funcs.sd_box2(p[1], p[2], hs + b, 2.0 * hs + b),
                                funcs.sd_box2(p[1], p[2], hs, 2.0 * hs))
       return funcs.sd_extrude(ring, p[0], 0.5 * prm[1])


   @wp.func
   def tall_opening(y: float, z: float, hs: float, prm: wp.vec4f) -> float:
       return funcs.sd_box2(y, z, hs, 2.0 * hs)


   @dataclass(frozen=True)
   class TallFrame(GateShape):
       border: float = 0.3
       depth: float = 0.05
       sdf = tall_sdf
       opening = tall_opening

       def params(self):
           return (self.border, self.depth)

.. snippet: after

   tall = tools.GateCollision(TallFrame(), 0.1)
   assert tall.name == "collision"

Pass it anywhere a built-in shape goes (``tools.GateCollision(TallFrame(), 0.1)``,
``CourseConfig(gate_shape=TallFrame(), agent_radius=0.1)``). The parameters travel as a
kernel argument, so a new ``border`` or ``depth`` never recompiles; one kernel is built
and cached per SDF function, at construction and never inside a CUDA graph capture. A
shape may define ``validate()`` to raise ``ValueError`` on bad parameters.

**Compared with the 0.3 frame checker.** ``SquareFrame(t, d)`` hits exactly where the
removed ``FrameChecker`` did. ``depth`` can differ inside the corner overlaps: the old
checker took the deepest of four member boxes, whereas the SDF is the exact distance to
the frame. The migration rules are in the 0.4.0 entry of ``CHANGELOG.md``.

Validity and stacked routes
----------------------------

Gate center separation and proper bar-crossing checks are **XY** checks; putting
crossing bars at different altitudes does not exempt them. Route chords may cross
in XY because gate validity does not check the route for self-intersection. That
permits an over/under flight path, while the physical gate bars still obey the
projected validity rules. Gate-shape collision is a separate runtime query.

.. _gates-3d-migration:

Read 3D arrays and poses
------------------------

All positions are ``vec3f`` (reshape ``[E,G,3]``); orientations are ``quatf``
(``[E,G,4]``, x/y/z/w). A left-axis vector is
``wp.quat_rotate(q, wp.vec3f(0,1,0))``; the up axis rotates ``(0,0,1)``.
``forward`` is the physical plane normal; ``tangent`` is the route direction.
Bind stable ``vec3f`` agent position buffers and, for box queries, ``quatf``
orientations and ``vec2f`` half-extents. The identity quaternion is ``(0,0,0,1)``.
