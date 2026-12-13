"""Configuration dataclasses for track and gate generation (Layer 0).

Zero imports from any other ``track_gen`` subpackage.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["GateGenConfig", "TrackGenConfig"]

def _validate_z_fields(cfg) -> None:
    """Shared Z-profile validation for ``TrackGenConfig`` and ``GateGenConfig``.

    Operates purely on the ``z_*`` attribute names both configs carry on the same
    terms (min/max ordering, non-negative knobs), so a single call site works for
    either dataclass's ``__post_init__``. ``z_profile`` membership is not checked
    here: in both configs it names any registered elevation stage and is resolved
    through the registry at ``TrackGenerator`` / ``GateGenerator`` construction.
    """
    if float(cfg.z_min) > float(cfg.z_max):
        raise ValueError(
            f"z_min must be <= z_max, got {cfg.z_min!r} > {cfg.z_max!r}"
        )
    if float(cfg.z_max_step) < 0.0:
        raise ValueError(
            f"z_max_step must be >= 0, got {cfg.z_max_step!r}"
        )
    if float(cfg.z_noise_amplitude) < 0.0:
        raise ValueError(
            "z_noise_amplitude must be >= 0, got "
            f"{cfg.z_noise_amplitude!r}"
        )
    if int(cfg.z_noise_harmonics) < 1:
        raise ValueError(
            f"z_noise_harmonics must be >= 1, got {cfg.z_noise_harmonics!r}"
        )
    if float(cfg.z_valid_grade) < 0.0:
        raise ValueError(
            f"z_valid_grade must be >= 0, got {cfg.z_valid_grade!r}"
        )


def _validate_invalid_policy(cfg) -> None:
    """Check the invalid-output policy without loading generators or plugins."""
    if cfg.on_invalid not in ("keep", "poison"):
        raise ValueError(f"on_invalid must be 'keep' or 'poison', got {cfg.on_invalid!r}")


def _check_generator_params(cfg) -> None:
    """Registry-free type check of ``generator_params`` (the generator resolves and
    validates the value at construction)."""
    gp = cfg.generator_params
    if gp is not None and not isinstance(gp, Mapping) and not (
            dataclasses.is_dataclass(gp) and not isinstance(gp, type)):
        raise TypeError("generator_params must be a Params instance, a mapping of its "
                        f"fields, or None; got {type(gp).__name__}")


@dataclass(frozen=True)
class TrackGenConfig:
    """Single configuration object passed to every stage of the pipeline.

    Fields configure the fixed-shape Warp pipeline.

    Per-generator parameters: each generator declares its own Params class
    (``track_gen.plugin.registry.describe("generator", name).params_schema``). Set
    them either through the flat fields below (the built-in generators' knobs, e.g.
    ``polar_num_knots``) or through ``generator_params`` (a Params instance or a mapping
    of its fields, e.g. ``generator_params={"polar_num_knots": 9}``), not both with
    different values. The generator-specific rules (``voronoi_control_points >= 6``,
    the ``repulsive_*`` rules, ...) are checked when the generator is constructed, and
    only for the selected generator.

    Attributes
    ----------
    generator : str
        Registered generator name.  One of ``"bezier"`` (default), ``"hull"``,
        ``"polar"``, ``"voronoi"``, ``"checkpoint"`` or ``"repulsive"``, or a name a
        plugin registered.  Resolved through ``track_gen.plugin.registry`` (kind
        ``"generator"``) at ``TrackGenerator`` construction time.
    device : str
        Warp device string: ``"cpu"`` (GPU-free, for tests/CI) or ``"cuda"``
        (captures a replay graph on first ``generate()`` call).
    num_envs : int
        Number of environments in the batch.  Must be >= 1.  Determines the
        leading dimension of all output arrays.

    min_num_points : int
        Minimum Bezier/hull corner-anchor count per env.  Must be >= 2.  Shared
        by the ``"bezier"`` and ``"hull"`` generators: each env's count is uniform on
        ``[min_num_points, max_num_points]``.  Dynamic: the initial
        value of the generator's per-env ``int32`` ``min_num_points``
        (``gen.params["generator"].set("min_num_points", k)`` checks ``[2,
        max_num_points]``; an array is clamped to it at use).  Raising it only
        narrows the count toward ``max_num_points``.
    max_num_points : int
        Maximum corner-anchor count per env.  Must be >= ``min_num_points``.  A
        wider range adds more per-env diversity in corner count.  Static (it sizes
        the corner buffers).
    num_points_per_segment : int
        Dense Bezier (or Catmull-Rom) samples emitted per corner-to-corner segment
        before arc-resampling to ``num_points``.  Must be >= 2; higher values give
        the arc-resampler a finer cumulative-arc-length grid, reducing interpolation
        error.
    min_point_distance : float
        Minimum grid-cell spacing for corner-position sampling.  Must be in
        ``(0, 0.5]``.  Governs the cell grid as
        ``num_cells = int(1 / (min_point_distance * 2))``.
    rad : float
        Cubic-Bezier handle length as a fraction of the segment chord — the primary
        curviness dial.  Typical range ``[0.2, 0.6]``.  Only live when
        ``rad <= handle_clamp_frac``; if ``rad`` exceeds the clamp,
        ``handle_clamp_frac`` binds every segment and ``rad`` has no effect (see
        ``handle_clamp_frac``).  Must be in ``[0, 1]``.  Dynamic:
        the initial value of the generator's per-env ``rad``
        (``gen.params["generator"]["rad"]``, ``randomize={"generator.rad": ...}``).
    edgy : float
        Corner-tangent blend weight.  Converted internally as
        ``p = atan(edgy) / pi + 0.5``.  At 0.0 (default), ``p = 0.5`` gives a
        symmetric bisector tangent; larger positive values push ``p`` toward 1,
        making turns asymmetrically sharper (outgoing-edge-dominant).
    scale : float
        Isotropic scale multiplier applied to sampled corner positions.  Scales all
        track coordinates; interacts with ``spacing`` and ``half_width`` through
        the coordinate range.
    handle_clamp_frac : float
        Adaptive Bezier-handle clamp.  Each corner's handle is capped at
        ``handle_clamp_frac * (its shorter incident edge)`` to prevent overshoot
        past a nearby corner.  Set equal to ``rad`` (the default) so the clamp only
        trims genuine overshoot; set below ``rad`` to bind every handle regardless
        of ``rad`` (producing near-polygonal tracks); set very large to disable.
        Tracks that still self-cross after clamping fall back to their corner
        polygon (~5% at 0.4), which XPBD re-rounds.  Must be >= 0.  Dynamic
        (per env, like ``rad``).

    hull_displacement : float
        *Hull generator only.*  Maximum per-edge radial midpoint displacement as a
        fraction of the centroid-to-midpoint distance.  At 0.0 the method collapses
        toward a plain angle-sorted loop; larger values (typical range ``[0.1, 0.4]``)
        bulge or pinch lobes for more racing-shape variety, at the cost of a higher
        downstream relaxation burden.  Must be in ``[0, 1]``; dynamic (per env).

    checkpoint_count : int
        *Checkpoint generator only.*  Number of radial checkpoints (``C``).  Must
        be >= 3.  More checkpoints produce wavier tracks (chicane count scales ~C);
        fewer produce calmer, rounder tracks.  CarRacing canonical default: 12.
    checkpoint_radius_min_frac : float
        Inner-radius fraction for checkpoint placement.  Checkpoint radii are drawn
        from ``U(checkpoint_radius_min_frac * R, R)`` where ``R = 1``.  Must be in
        ``[0, 1)``.  The CarRacing canonical value 0.33 gives the inlets.  Dynamic
        (per env): ``set`` and ``randomize=`` accept the declared bound ``1.0``
        (every checkpoint on the outer radius), and a per-env array value is clamped
        to ``[0, 1]``; construction requires a configured value in ``[0, 1)``.
    checkpoint_angle_jitter : float
        Angular jitter as a fraction of the per-checkpoint angular slot
        (``slot = 2*pi/C``).  Must be in ``[0, 1]`` (dynamic, per env); below 1 each
        checkpoint stays near its slot; above 0.5 adjacent checkpoints may swap
        angular order.  Default 0.55.
    checkpoint_turn_rate : float
        Maximum heading change (radians) per steering step.  Bounds path curvature;
        too large allows kinks, too small prevents tracking the inlets.  Must be in
        ``[0, pi]``; dynamic (per env).  Default 0.42.
    checkpoint_steer_gain : float
        Proportional steering gain toward the current target bearing, in ``(0, 1]``.
        Controls how aggressively the heading chases each checkpoint per step, coupled
        to one lap by the fixed step length ``dl``.  Default 0.65.
    checkpoint_lookahead_frac : float
        Advance-to-next-checkpoint threshold as a fraction of outer radius ``R``.
        The path moves to the next checkpoint once within
        ``checkpoint_lookahead_frac * R`` of the current target, keeping flow from
        stalling at each checkpoint.  Default 0.16.
    checkpoint_best_of_k : int
        Best-of-K candidate count.  Must be >= 1.  Generates ``K`` decorrelated
        candidates per env and keeps the one with the fewest self-intersections
        (deterministic argmin; ties broken by lowest ``k``).  Replaces CarRacing's
        unbounded reject-retry with a bounded, graph-capturable pool; K=4 leaves
        ≲0.4% of tracks with a pre-relax self-intersection at the default config.
    checkpoint_clip_fallback : bool
        Opt-in single-crossing clip fallback (default ``False``).  When ``True``,
        the first self-crossing of the selected centerline is clipped: split at the
        intersection point, keep the longer sub-loop arc, resample to ``num_points``.
        A capture-time Python branch; the captured graph stays fixed either way.

    polar_num_knots : int
        *Polar generator only.*  Number of periodic cubic-spline control knots.
        More knots add higher-frequency shape variety.  Default 12.
    polar_radial_jitter : float
        *Polar generator only.*  Radial jitter magnitude for polar control knots, as
        a fraction of the base radius.  Must be in ``[0, 0.85]`` (keeps radii
        positive; a value outside is rejected, not clamped);
        larger values produce more eccentric track shapes.  Dynamic (per env).
        Default 0.60.
    polar_angular_jitter : float
        *Polar generator only.*  Angular jitter per polar knot, as a fraction of one
        knot spacing (``2*pi/K``), so the sorted order is preserved without a runtime
        sort.  Must be in ``[0, 0.45]`` (rejected outside, not clamped).  Larger values
        add more angular irregularity.  Dynamic (per env).  Default 0.30.

    voronoi_num_sites : int
        *Voronoi generator only.*  Total cell sites in the fixed site field.  Must
        be >= ``voronoi_control_points``.  More sites enrich anchor-snap targets at
        the cost of a larger all-sites scan.  Default 256.
    voronoi_site_layout : str
        *Voronoi generator only.*  Site distribution layout.  One of ``"ring"``
        (uniform box fill — NOT an annular band; name kept for config compatibility),
        ``"void_ring"`` (default — annular band with center void,
        r ∈ [0.14·box, 0.52·box], biased for usable closed loops),
        ``"clustered"`` (6 radial Gaussian clusters with ~22% annular fallback per
        site), or ``"mixed"`` (65% annular sites blended with 35% uniform box fill).
    voronoi_control_points : int
        *Voronoi generator only.*  Number of angular anchor sites selected from the
        site field (``K``).  Must be >= 6 for Chaikin/Catmull-Rom densification to
        produce a smooth loop.  More control points add local features and can raise
        the downstream relaxation burden.
    voronoi_radial_variation : float
        *Voronoi generator only.*  Radial modulation of anchor target positions.
        Must be in ``[0, 0.85]``.  At 0, all targets are placed at a uniform annulus
        radius; larger values allow more eccentric loops.  Dynamic (per env).
        Default 0.62.
    voronoi_angular_jitter : float
        *Voronoi generator only.*  Angular jitter of the anchor sector targets, in
        radians (added to each target angle).  Must be in ``[0, pi]`` (useful up to
        ~0.5).  Larger values randomise the angular spacing of targets.  Dynamic
        (per env).  Default 0.08.

    repulsive_grow_mult_min : float
        *Repulsive generator only.*  Lower bound of the per-env target-perimeter
        multiplier draw ``U(min, max)``: the grown loop's target perimeter is
        ``grow_mult * 2π * r_init``. Default 2.0. Higher targets may be infeasible
        under the permanent obstacle and road-width constraints.

        .. warning::

            The ``repulsive`` generator runs a bounded iterative optimizer; measure
            its cost for your batch and device (:doc:`/generators/repulsive`). It is
            graph-captured on CUDA like the other generators; its loop has a fixed
            iteration bound (its own graph on CUDA 12.4+ and eager ``cpu`` calls stop
            at the first stall window after every env has frozen; eager ``cuda`` calls
            and plain ``torch.cuda.graph`` captures run the full bound).  Regenerate on
            a **slow cadence**
            or in **staggered per-env slices**, not every frame.
    repulsive_grow_mult_max : float
        *Repulsive generator only.*  Upper bound of the target-perimeter multiplier
        draw.  Must be >= ``repulsive_grow_mult_min``.  Overfill ratio ≈
        ``grow_mult / repulsive_domain_init_ratio``.
    repulsive_domain_frac : float
        *Repulsive generator only.*  Confinement-disc radius as a fraction of the
        world-scale reference length (``r_dom = repulsive_domain_frac * scale_ref *
        config.scale``).  Sets the grown curve's absolute scale vs ``half_width``.
        Must be > 0.  Tighter → richer folds.
    repulsive_domain_init_ratio : float
        *Repulsive generator only.*  Ratio ``r_dom / r_init`` of the domain radius to
        the initial seed-circle radius.  Must be > 1.  Reference value 4.0.
    repulsive_obstacle_count_min : int
        *Repulsive generator only.*  Lower bound of the per-env inner-disc obstacle
        count ``k ~ randi[min, max]``.  Must be >= 1.
    repulsive_obstacle_count_max : int
        *Repulsive generator only.*  Upper bound of the inner-disc count.  Must be >=
        ``repulsive_obstacle_count_min``.
    repulsive_obstacle_radius_min_frac : float
        *Repulsive generator only.*  Lower bound of the inner-disc radius as a fraction
        of ``r_dom``.  Must be > 0.
    repulsive_obstacle_radius_max_frac : float
        *Repulsive generator only.*  Upper bound of the inner-disc radius fraction.
        Must be >= ``repulsive_obstacle_radius_min_frac``.
    repulsive_ratchet_rate : float
        *Repulsive generator only.*  Per-iteration length-growth factor of the hard
        target ratchet. Must be > 0. Only feasible growth is accepted; an unmet
        target at the iteration bound reports invalid.
    repulsive_alpha : float
        *Repulsive generator only.*  Tangent-point exponent alpha. Must be > 1.
    repulsive_beta : float
        *Repulsive generator only.*  Tangent-point energy exponent beta; obstacle
        inverse power is ``p = beta - alpha``. Requires ``alpha + 2 <= beta < 2*alpha + 1``.
    repulsive_tau : float
        *Repulsive generator only.* Energy-scaled gradient step with bounded
        backtracking. Must be > 0; stationarity is measured independently of this value.
    repulsive_stages : tuple of int
        *Repulsive generator only.*  Coarse-to-fine resolution schedule ``N = 64 →
        128 → 256``.  Must be non-empty, strictly increasing, and each a positive
        multiple of 4.  The last entry must equal ``num_points`` (the tail input
        resolution) when ``generator == "repulsive"``.
    repulsive_settle_iters : int
        *Repulsive generator only.*  Settle-phase iteration budget above the ratchet.
    repulsive_resample_every : int
        *Repulsive generator only.* Interval between arc-length resampling proposals;
        proposals must preserve clearance and decrease the shape energy.
    repulsive_stall_window : int
        *Repulsive generator only.* Iterations between optional early-stop checks.
        A frozen environment remains unchanged through the remaining growth windows.
    repulsive_stall_area_tol : float
        *Repulsive generator only.* Early-stop tolerance for relative area change,
        accepted motion per mean edge, and dimensionless projected stationarity.
        Actual target length and genuine progress or numerical stationarity are also
        required. A feasible budget output can be valid while still unfrozen.

    half_width : float
        Track half-width in the same coordinate units as the centerline.  Must be
        > 0.  All spacing, relaxation, and inflation distances couple to this value:
        ``spacing`` defaults to ``0.6 * half_width``; the XPBD separation target is
        ``2 * half_width * (1 + relax_margin)``; ``N_max`` headroom scales with
        ``1 / half_width`` at a given track scale.

    relax_enable : bool
        When ``True`` (default), the XPBD relaxation solve runs before inflation.
        When ``False``, the constant-spacing centerline is inflated directly; useful
        for ablation studies but typically produces lower-quality tracks.
    relax_solver : str
        The relax stage ``TrackGenerator`` runs: any registered ``relax`` stage
        (``track_gen.plugin.registry.available("relax")``; default ``"xpbd"``, the
        XPBD solver configured by the ``relax_*`` fields below; a plugin stage gets
        its ``Params.from_legacy(config)``). Resolved at ``TrackGenerator``
        construction, which raises ``ValueError`` listing the available names for an
        unknown one.  ``"energy"`` (Adam) and ``"tp_sobolev"`` are oracle-only
        backends in ``tests/_oracle/relaxation.py``, not relax stages:
        ``TrackGenerator`` rejects them.
    relax_tol : float
        Validity thickness tolerance.  The minimum valid track half-width is
        ``(1 - relax_tol) * half_width``.  Default 0.02 (2% tolerance).
    relax_band : int or None
        Bead-index exclusion band for the separation constraint.  ``None`` (default)
        auto-computes ``round(2 * half_width / L0)`` per track, where ``L0`` is the
        rest edge length.  Set explicitly to override the per-track auto-band.
    relax_iters : int
        Number of XPBD Jacobi sweeps.  Default 50.  Each sweep applies separation,
        spacing, and bending corrections; with the default Chebyshev-accelerated
        solve (``relax_accel="chebyshev"``), 50 sweeps are calibrated for ~0.999
        end-to-end valid yield at the library defaults (matching what 150 plain
        Jacobi sweeps used to need).
    relax_accel : str
        Iteration-acceleration scheme for the XPBD Jacobi sweeps.  ``"chebyshev"``
        (default) applies Chebyshev semi-iterative acceleration (Macklin et al.
        2014): after ``relax_cheby_start`` plain warmup sweeps, each sweep blends
        the Jacobi update with the current and previous iterates using a
        host-precomputed omega recurrence. Its benefit depends on the constraint system;
        ``"none"`` runs plain damped Jacobi.
    relax_cheby_rho : float
        Chebyshev spectral-radius estimate of the underlying Jacobi iteration.
        Must be in ``[0, 1)``.  Default 0.98.  Larger values accelerate the
        long-wavelength modes harder but risk overshoot on the nonsmooth
        separation contacts; values >= 0.99 were observed to reduce yield.
    relax_cheby_gamma : float
        Chebyshev under-relaxation factor applied to the Jacobi step inside the
        blend.  Must be in ``(0, 1]``.  Default 0.9.  Values below 1 damp the
        contact-switching noise that acceleration would otherwise amplify.
    relax_cheby_start : int
        Sweep index at which Chebyshev acceleration engages; earlier sweeps run
        plain Jacobi so the separation contact set settles first.  Must be >= 1.
        Default 8.
    relax_smooth_passes : int
        Number of shrink-free Taubin smoothing passes applied after the main sweep
        loop.  Must be >= 0.  Default 5.  Each pass is two Laplacian half-steps
        (:math:`\\lambda > 0` then :math:`\\mu < -\\lambda`), which removes the
        sub-``R_min`` curvature noise the bending guard's deadband cannot see (bending
        only fires below the minimum radius; gentler wiggles are invisible to all three
        constraints) without shrinking corners through the validity gate the way a plain
        Laplacian would.  0 disables the smoothing tail entirely.
    relax_smooth_spacing_iters : int
        Number of spacing-only polish sweeps applied after the Taubin passes.  Must be
        >= 0.  Default 10.  Each is the ordinary edge-spacing correction with separation
        and bending off, restoring bead uniformity that the Taubin passes perturb.  0
        disables the polish.

    relax_sep_every : int
        Broadphase refresh interval in sweeps.  Must be >= 1.  At 1, the dense
        ``O(count²)`` separation scan (or cache rebuild) runs every sweep.  At
        ``K > 1`` with ``relax_sep_cache_slots == 0``, the dense scan is skipped
        between refreshes (fast but may miss transient contacts).  With
        ``relax_sep_cache_slots > 0``, this is the cache-rebuild interval; the exact
        narrowphase still runs every sweep on cached candidates.  Default 20: the
        broadphase is built at sweep 0 and refreshed only at multiples of this
        interval, so runs shorter than ``relax_sep_every`` sweeps never refresh it
        mid-solve. Choose the cadence and skin together to retain candidate contacts.
    relax_sep_cache_slots : int
        Broadphase candidate cache capacity per bead.  0 disables the cache (uses
        the dense cadenced scan).  When > 0, each bead stores up to this many
        non-neighbour candidate indices; the exact separation push runs against
        cached candidates every sweep.  Larger values reduce missed contacts at the
        cost of memory and narrowphase work.  Default 16.
    relax_sep_cache_skin : float
        Broadphase skin as a fraction of the exact separation target.  Must be >= 0.
        The cache stores candidates within ``target * (1 + skin)``; the exact
        narrowphase test still requires ``dist < target``.  Skin 0 is fastest;
        positive values retain candidates that may enter contact during a long cache
        interval.  Default 0.5.
    relax_sep_relax : float
        Scale applied to the separation-constraint correction.  Default 1.0 (full
        correction).  Reduce toward 0 to soften separation enforcement.
    relax_spc_relax : float
        Scale applied to the edge-spacing (rest-length) correction.  Default 1.0.
        Reduce to allow more spacing deviation.
    relax_bend_relax : float
        Scale applied to the bending/radius-guard correction.  Default 1.5 (slightly
        over-corrects to quickly remove sharp corners introduced by separation
        pushes).  Reduce if the solver oscillates.
    relax_margin : float
        Fractional expansion of the separation target beyond the road diameter:
        ``target = 2 * half_width * (1 + relax_margin)``.  Default 0.15 (15%
        margin).  Leaves room for the downstream thickness validity gate.

    num_points : int
        Intermediate dense-resample resolution (``N``) used before the
        constant-spacing step.  Default 256.  The constant-spacing resampler then
        derives ``count[e] = floor(perimeter / spacing) + 1`` real points per env.
    spacing : float or None
        Constant arc-length step in coordinate units between adjacent output points.  ``None``
        (default) auto-couples to ``0.6 * half_width`` — the relaxation-friendly
        value; a fixed default would be wrong as ``half_width`` varies.  The field
        retains ``None`` so ``dataclasses.replace(config, half_width=...)`` derives
        the new spacing automatically. Read ``resolved_spacing`` for the numeric
        step. An explicit spacing stays fixed when the width changes. Must resolve
        to > 0.
    N_max : int
        Output buffer width: maximum constant-spacing points per track.  Tracks
        whose true ``count[e]`` exceeds ``N_max`` are truncated, flagged in
        ``Track.truncated`` and fail validity.
        Default 384. Budget at least ``floor(max_perimeter / spacing) + 1``
        slots, with headroom for the largest size and post-relaxation perimeter.
        Raise ``N_max`` or coarsen ``spacing`` for finer or larger courses.

    turning_tol : float
        Absolute angular tolerance in radians for the turning-number validity gate.
        Tracks whose signed curvature integral deviates from the expected full turn by
        more than this tolerance are marked invalid.  Default 0.1.
    w_floor : float
        Width floor for validity.  Every real track point must have computed
        half-width > ``w_floor``.  Default ``1e-3``.  Guards against near-degenerate
        geometry that passes the global thickness check.
    validity_border_check : bool
        When ``True``, an explicit border self-intersection check is added to the
        validity gate. Default ``False``. It tests proper nonadjacent segment
        crossings within each inner/outer border, adding two ``O(N²)`` passes.
        Thickness uses sampled bead distances and local curvature; it is not an
        exact segment-separation proof, so the optional check can add rejections.
        It does not test crossings between the inner and outer loops.

    z_profile : str
        Per-point altitude (Z) profile: the name of a registered ``elevation``
        stage (``track_gen.plugin.registry.available("elevation")``), resolved at
        ``TrackGenerator`` construction (an unknown name raises ``ValueError``
        listing the available ones; the config itself only checks it is a
        non-empty string).  The built-ins: ``"flat"`` (default, every real point
        at ``z_base``), ``"uniform"`` (i.i.d. uniform in ``[z_min, z_max]``),
        ``"random_walk"`` (Brownian-bridge walk clamped to ``[z_min, z_max]``
        with a per-step grade cap of ``z_max_step``), or ``"noise"`` (periodic
        harmonic noise around ``z_base``), applied along the resampled
        centerline's plan-view arc length.  A plugin profile gets its
        ``Params.from_legacy(config)`` (it may read the flat ``z_*`` fields).
    z_base : float
        Baseline altitude for the ``"flat"``, ``"random_walk"``, and
        ``"noise"`` profiles.  Default 0.0.
    z_min : float
        Lower altitude clamp for ``"uniform"``, ``"random_walk"``, and
        ``"noise"``.  Must be <= ``z_max``.  Default 0.0.  Dynamic (the
        elevation stage's per-env ``gen.params["elevation"]["z_min"]``).
    z_max : float
        Upper altitude clamp for ``"uniform"``, ``"random_walk"``, and
        ``"noise"``.  Must be >= ``z_min``.  Default 0.0.  Dynamic (per env).
    z_max_step : float
        *Random-walk profile only.*  Maximum ``|dz|`` per unit plan-view arc
        length (a grade cap), applied per random-walk step before the
        closure bridge.  Must be >= 0.  Default 0.0.  Dynamic (per env); inert
        in a closed window ``z_min == z_max``.
    z_noise_amplitude : float
        *Noise profile only.*  Amplitude of the harmonic altitude
        oscillation around ``z_base``.  Must be >= 0.  Default 0.0.  Dynamic
        (per env); clipped by the window: use a wide, symmetric one.
    z_noise_harmonics : int
        *Noise profile only.*  Number of summed harmonics in the periodic
        noise field.  Must be >= 1.  Default 3.
    z_control_points : int
        Number of arc-length-spaced altitude control knots.  Altitude is decided
        at these knots and interpolated between them with a periodic monotone
        cubic, so smoothness is independent of the resampled point count.  Must
        be >= 3.  Applies to ``z_profile="uniform"`` and ``"random_walk"``;
        inert for ``"flat"`` (constant) and ``"noise"`` (analytically smooth —
        use ``z_noise_harmonics`` for its frequency).  Default 10.
    z_valid_grade : float
        Maximum allowed ``|dz|``/ds grade for post-hoc course validity checking,
        where ``ds`` is measured along the PLAN-VIEW (XY) arc length, not the
        3D lifted arc length.  0 disables the check.  Must be >= 0.  Default 0.0.

    size : float
        Per-env course-size multiplier: the INITIAL value of the
        selected generator's dynamic ``size`` (``generator.size``; per-env values:
        ``gen.params["generator"]``, ``randomize={"generator.size": (lo, hi)}``),
        applied where the generator applies ``scale`` (bezier / hull: the corner
        grid, so it equals ``scale`` there at ``scale=1``; polar / voronoi /
        checkpoint: the normalization target; repulsive: its output).  It scales the
        plan view only: ``half_width``, ``spacing`` and every ``z_*`` stay absolute.
        Not the batch size (``num_envs``).  In ``[0.1, 10]``, default 1.0; a generator
        that declares no ``size`` (``external``, a plugin without the field) refuses
        a value other than 1.  The only construction-time route for ``Course``.  Size
        up with ``N_max`` (truncated envs fail validity).

    generator_params : Params, Mapping or None
        The selected generator's parameters.  ``None`` (default): the generator's
        ``Params.from_legacy(config)`` (for the built-ins, the flat fields above).  A
        Params instance of the generator's class, or a mapping of its fields (left-out
        keys take the class defaults; unknown keys raise listing the valid fields):
        the generator's complete parameter set.  A flat field the selected built-in
        owns must then stay at its default or equal the given value.  Switching
        generators means resetting it to ``None``.  Resolved and validated at
        ``TrackGenerator`` construction; ``TrackGenerator.config`` reports it
        normalised to the Params instance.
    """

    # --- Generator selection + batching ---
    generator: str = "bezier"
    device: str = "cpu"
    num_envs: int = 1

    # --- Bezier params ---
    min_num_points: int = 9
    max_num_points: int = 13
    num_points_per_segment: int = 30
    min_point_distance: float = 0.05
    rad: float = 0.4
    edgy: float = 0.0
    scale: float = 1.0
    handle_clamp_frac: float = 0.4

    # --- Hull generator params (generator="hull") ---
    hull_displacement: float = 0.15

    # --- Checkpoint-steering generator params (generator="checkpoint", method #5) ---
    checkpoint_count: int = 12
    checkpoint_radius_min_frac: float = 0.33
    checkpoint_angle_jitter: float = 0.55
    checkpoint_turn_rate: float = 0.42
    checkpoint_steer_gain: float = 0.65
    checkpoint_lookahead_frac: float = 0.16
    checkpoint_best_of_k: int = 4
    checkpoint_clip_fallback: bool = False


    # --- Polar / Fourier params ---
    polar_num_knots: int = 12
    polar_radial_jitter: float = 0.60
    polar_angular_jitter: float = 0.30

    # --- Voronoi / graph-cycle generator params (generator="voronoi") ---
    voronoi_num_sites: int = 256
    voronoi_site_layout: str = "void_ring"  # {"ring", "void_ring", "clustered", "mixed"}
    voronoi_control_points: int = 18
    voronoi_radial_variation: float = 0.62
    voronoi_angular_jitter: float = 0.08
    # --- Repulsive-growth generator params (generator="repulsive") ---
    repulsive_grow_mult_min: float = 2.0
    repulsive_grow_mult_max: float = 3.0
    repulsive_domain_frac: float = 0.35
    repulsive_domain_init_ratio: float = 4.0
    repulsive_obstacle_count_min: int = 8
    repulsive_obstacle_count_max: int = 12
    repulsive_obstacle_radius_min_frac: float = 0.02
    repulsive_obstacle_radius_max_frac: float = 0.045
    repulsive_ratchet_rate: float = 0.012
    repulsive_alpha: float = 3.0
    repulsive_beta: float = 6.0
    repulsive_tau: float = 0.4
    repulsive_stages: tuple[int, ...] = (64, 128, 256)
    repulsive_settle_iters: int = 40
    repulsive_resample_every: int = 25
    repulsive_stall_window: int = 16
    repulsive_stall_area_tol: float = 0.05


    # --- Width params ---
    half_width: float = 0.1

    # --- Relaxation: backend selection + scale ---
    relax_enable: bool = True
    relax_solver: str = "xpbd"            # {"xpbd","energy","tp_sobolev"}
    relax_tol: float = 0.02
    relax_band: int | None = None
    relax_iters: int = 50
    relax_accel: str = "chebyshev"        # {"none","chebyshev"}
    relax_cheby_rho: float = 0.98
    relax_cheby_gamma: float = 0.9
    relax_cheby_start: int = 8
    relax_smooth_passes: int = 5
    relax_smooth_spacing_iters: int = 10
    relax_sep_every: int = 20
    relax_sep_cache_slots: int = 16
    relax_sep_cache_skin: float = 0.5
    relax_sep_relax: float = 1.0
    relax_spc_relax: float = 1.0
    relax_bend_relax: float = 1.5
    relax_margin: float = 0.15


    # --- Output params ---
    num_points: int = 256  # N: intermediate dense->resample resolution before constant-spacing
    spacing: float | None = None
    N_max: int = 384

    # --- Robustness params ---
    turning_tol: float = 0.1
    w_floor: float = 1e-3
    validity_border_check: bool = False

    # --- Z-profile (altitude) params, shared with GateGenConfig via _validate_z_fields ---
    z_profile: str = "flat"
    z_base: float = 0.0
    z_min: float = 0.0
    z_max: float = 0.0
    z_max_step: float = 0.0
    z_noise_amplitude: float = 0.0
    z_noise_harmonics: int = 3
    z_control_points: int = 10
    z_valid_grade: float = 0.0

    # --- Per-env size (roadmap PR13d): the initial value of the dynamic size ---
    size: float = 1.0

    # --- Per-generator parameters (None | Params instance | mapping of its fields) ---
    generator_params: Any = None

    on_invalid: str = "poison"

    @property
    def resolved_spacing(self) -> float:
        """The explicit spacing, or ``0.6 * half_width`` when automatic (``None``)."""
        # Preserve multiplication order for NumPy scalar widths as well as Python floats.
        return float(0.6 * self.half_width) if self.spacing is None else float(self.spacing)

    def __post_init__(self):
        _validate_invalid_policy(self)
        if int(self.num_envs) < 1:
            raise ValueError(f"num_envs must be >= 1, got {self.num_envs!r}")
        if float(self.half_width) <= 0.0:
            raise ValueError(f"half_width must be > 0, got {self.half_width!r}")
        _check_generator_params(self)
        # Generator-specific rules (point family, num_points_per_segment, voronoi_*,
        # repulsive_*, checkpoint_*) live in the generators' Params.validate() and run
        # at generator construction, for the selected generator only.
        if int(self.relax_sep_every) < 1:
            raise ValueError(f"relax_sep_every must be >= 1, got {self.relax_sep_every!r}")
        if int(self.relax_sep_cache_slots) < 0:
            raise ValueError(
                f"relax_sep_cache_slots must be >= 0, got {self.relax_sep_cache_slots!r}")
        if float(self.relax_sep_cache_skin) < 0.0:
            raise ValueError(
                f"relax_sep_cache_skin must be >= 0, got {self.relax_sep_cache_skin!r}")

        # Chebyshev-acceleration validation: rho is a spectral-radius estimate (< 1 or
        # the omega recurrence diverges), gamma in (0, 1] keeps the blended step a
        # damped Jacobi step, and start >= 1 guarantees at least one plain warmup
        # sweep before the previous-iterate blend engages.
        if str(self.relax_accel) not in ("none", "chebyshev"):
            raise ValueError(
                f"relax_accel must be 'none' or 'chebyshev', got {self.relax_accel!r}")
        if not (0.0 <= float(self.relax_cheby_rho) < 1.0):
            raise ValueError(
                f"relax_cheby_rho must be in [0, 1), got {self.relax_cheby_rho!r}")
        if not (0.0 < float(self.relax_cheby_gamma) <= 1.0):
            raise ValueError(
                f"relax_cheby_gamma must be in (0, 1], got {self.relax_cheby_gamma!r}")
        if int(self.relax_cheby_start) < 1:
            raise ValueError(
                f"relax_cheby_start must be >= 1, got {self.relax_cheby_start!r}")

        # Post-solve smoothing tail: both counts are simple non-negative sweep budgets
        # (0 disables). No cross-constraint between them — either may run alone.
        if int(self.relax_smooth_passes) < 0:
            raise ValueError(
                f"relax_smooth_passes must be >= 0, got {self.relax_smooth_passes!r}")
        if int(self.relax_smooth_spacing_iters) < 0:
            raise ValueError(
                "relax_smooth_spacing_iters must be >= 0, got "
                f"{self.relax_smooth_spacing_iters!r}")

        # Only constant_spacing is supported: a constant link SIZE (~0.6*half_width) relaxes
        # to smoother, higher-yield tracks than a constant point COUNT, which over-resolves
        # the centerline (jagged XPBD -> folded roads).
        # Keep None as automatic intent so replacing half_width derives a new step.
        if self.spacing is not None and float(self.spacing) <= 0.0:
            raise ValueError(f"spacing must be > 0, got {self.spacing!r}")

        if not isinstance(self.z_profile, str) or not self.z_profile:
            raise ValueError(f"z_profile must be a non-empty string (an elevation stage "
                             f"name), got {self.z_profile!r}")
        _validate_z_fields(self)
        if int(self.z_control_points) < 3:
            raise ValueError(
                "z_control_points must be >= 3, got "
                f"{self.z_control_points!r}")


@dataclass(frozen=True)
class GateGenConfig:
    """Configuration for fixed-batch native gate sequence generation.

    Gate generators sample anchors directly.

    Attributes
    ----------
    generator : str
        Registered gate generator name.  One of ``"bezier"`` (default), ``"hull"``,
        ``"polar"``, ``"voronoi"``, or ``"checkpoint"``, or a name a plugin registered
        (``track_gen.plugin.registry``, kind ``"gate_generator"``).  Selects the anchor
        sampling family; only the anchor positions are used as gates.
    device : str
        Warp device string: ``"cpu"`` or ``"cuda"``.
    num_envs : int
        Number of environments in the batch.  Must be >= 1.

    min_gates : int
        Minimum real gate count per env.  Must be >= 2.
    max_gates : int
        Maximum real gate count per env.  Must be >= ``min_gates``.
    gate_radius : float
        Gate sphere radius: the sphere solve (``gate_relax.spheres``) separates gate
        centres to ``2 * gate_radius`` and ``validity.gate_default`` rejects real
        gates closer than that.  Must be >= 0.
    gate_solve_iters : int
        Maximum sphere-solve sweeps (0 skips the solve).  Must be >= 0.
    gate_width : float
        FULL physical gate bar width (visual/collision extent):
        ``GateSequence.half_size = 0.5 * gate_width``, the bar endpoints are
        ``position +/- half_size * left_axis``, and every env with a bar of non-zero
        half-size is bar-crossing checked.  Must be >= 0.  Does not affect anchor
        sampling geometry.  Dynamic: the initial value of
        ``gate_frames.default``'s per-env ``gate_width``
        (``gen.params["gate_frames"]``, ``randomize={"gate_frames.gate_width": ...}``).
    gate_ordering : str or None
        Gate output ordering: any registered ``order`` stage the generator supports
        (``track_gen.plugin.registry.available("order")``; checked at
        ``GateGenerator`` construction).  Built-ins: ``"ccw"`` (an angle sort around
        the env's anchor centroid, clockwise in a y-up frame),
        ``"raw"`` (the generator's own order) and ``"random_pairs"`` (random gate pairs
        for training objectives).  ``None`` (default): the generator's default order,
        resolved at ``GateGenerator`` (hence ``Course``) construction by
        ``bind_generator`` before the run config is built, with the rule of ``presets.gates(order=None)``
        and the conformance kit: its ``preferred["order"]`` when it accepts it, else
        ``"ccw"`` when it accepts it, else the first order it accepts.  That is
        ``"ccw"`` for the five built-ins, and ``"raw"`` for a generator that provides
        per-anchor attributes. The resolved run config holds the order name, never
        ``None``; the pipeline selects that ordering Stage before building downstream stages.

    min_num_points : int
        Minimum corner-anchor count per env for the bezier/hull point sampler.
        Must be >= 2.  Affects the number of sampled anchor positions.
    max_num_points : int
        Maximum corner-anchor count per env.  Must be >= ``min_num_points``.
    min_point_distance : float
        Minimum grid-cell spacing for anchor-position sampling.  Must be > 0.
        Governs the cell grid as ``num_cells = int(1 / (min_point_distance * 2))``.
    scale : float
        Isotropic scale multiplier for anchor positions.  Does affect the sampled
        anchor coordinates and hence gate positions.
    polar_num_knots : int
        *Polar generator only.*  Number of periodic cubic-spline control knots.
        Default 12.
    polar_radial_jitter : float
        *Polar generator only.*  Radial jitter magnitude for polar control knots,
        as a fraction of the base radius.  Must be in ``[0, 0.85]``; dynamic (per
        env).  Default 0.60.
    polar_angular_jitter : float
        *Polar generator only.*  Angular jitter per polar knot, as a fraction of one
        knot spacing (``2*pi/K``).  Must be in ``[0, 0.45]``; dynamic (per env).
        Default 0.30.

    voronoi_num_sites : int
        *Voronoi generator only.*  Total cell sites in the fixed site field.  Must
        be >= ``voronoi_control_points``.  Default 256.
    voronoi_site_layout : str
        *Voronoi generator only.*  Site distribution layout.  One of ``"ring"``,
        ``"void_ring"`` (default), ``"clustered"``, or ``"mixed"``.
    voronoi_control_points : int
        *Voronoi generator only.*  Anchor sites selected from the site field.  Must
        be >= 3 (the gate-native Voronoi path emits anchors directly as gates, so
        it needs only 3 for a non-degenerate ring — unlike ``TrackGenConfig``'s >= 6
        floor for Chaikin/Catmull-Rom densification).
    voronoi_radial_variation : float
        *Voronoi generator only.*  Radial modulation of anchor target positions.
        Must be in ``[0, 0.85]``; dynamic (per env).  Default 0.62.
    voronoi_angular_jitter : float
        *Voronoi generator only.*  Angular jitter of the anchor sector targets, in
        radians.  Must be in ``[0, pi]`` (useful up to ~0.5); dynamic (per env).
        Default 0.08.

    checkpoint_count : int
        *Checkpoint generator only.*  Number of radial checkpoints.  Must be >= 3.
        Default 12.
    checkpoint_radius_min_frac : float
        *Checkpoint generator only.*  Inner-radius fraction for checkpoint
        placement.  Must be in ``[0, 1)``; dynamic (per env; ``set`` /
        ``randomize=`` accept the declared bound ``1.0``).  Default 0.33.
    checkpoint_angle_jitter : float
        *Checkpoint generator only.*  Angular jitter as a fraction of the
        per-checkpoint angular slot.  Must be in ``[0, 1]``; dynamic (per env).
        Default 0.55.

    z_profile : str
        Per-gate altitude (Z) profile: any registered ``elevation`` stage (the same
        stages as tracks, their ports rewired to the gates; checked at
        ``GateGenerator`` construction).  Built-ins: ``"flat"`` (default, every real
        gate at ``z_base``), ``"uniform"`` (i.i.d. uniform in ``[z_min, z_max]``),
        ``"random_walk"`` (Brownian-bridge walk clamped to ``[z_min, z_max]`` with a
        per-step grade cap of ``z_max_step``), or ``"noise"`` (periodic harmonic noise
        around ``z_base``).  The gate pipeline's ``elevation`` stage, after the XY
        ordering/relaxation and before the 3D lift.
    z_base : float
        Baseline altitude for the ``"flat"``, ``"random_walk"``, and
        ``"noise"`` profiles.  Default 0.0.
    z_min : float
        Lower altitude clamp for ``"uniform"``, ``"random_walk"``, and
        ``"noise"``.  Must be <= ``z_max``.  Default 0.0.  Dynamic (per env, the
        elevation stage's ``gen.params["elevation"]["z_min"]``).
    z_max : float
        Upper altitude clamp for ``"uniform"``, ``"random_walk"``, and
        ``"noise"``.  Must be >= ``z_min``.  Default 0.0.  Dynamic (per env).
    z_max_step : float
        *Random-walk profile only.*  Maximum ``|dz|`` per unit plan-view arc
        length (a grade cap), applied per random-walk step before the
        closure bridge.  Must be >= 0.  Default 0.0.  Dynamic (per env); inert
        in a closed window ``z_min == z_max``.
    z_noise_amplitude : float
        *Noise profile only.*  Amplitude of the harmonic altitude
        oscillation around ``z_base``.  Must be >= 0.  Default 0.0.  Dynamic
        (per env); inert in a closed window ``z_min == z_max``: use a wide,
        symmetric one.
    z_noise_harmonics : int
        *Noise profile only.*  Number of summed harmonics in the periodic
        noise field.  Must be >= 1.  Default 3.
    z_valid_grade : float
        Maximum allowed ``|dz|``/ds chord grade for the course validity check
        (``validity.gate_default``).  0 disables the check.  Must be >= 0.
        Default 0.0.
    gate_align : str
        Gate-frame alignment mode.  ``"yaw_only"`` (default) keeps gate posts
        horizontal (the frame forward axis is the plan-view tangent projected
        onto the XY plane, so left/right posts share the center's altitude);
        ``"full_tangent"`` aligns the frame forward axis with the full 3D
        tangent, tilting posts to follow the course slope.

    size : float
        Per-env course-size multiplier: the INITIAL value of the
        dynamic ``size`` of the stage that holds it: ``generator.size`` for the
        ``"bezier"`` / ``"hull"`` gate generators (the anchor grid, after ``scale``),
        ``normalize.size`` for ``"polar"`` / ``"voronoi"`` / ``"checkpoint"`` (the
        normalization target).  It scales the gate layout's plan view only:
        ``gate_radius``, ``gate_width`` and the ``z_*`` fields stay absolute.  Not the
        batch size (``num_envs``).  In ``[0.1, 10]``, default 1.0; a pipeline with no
        stage declaring ``size`` refuses a value other
        than 1.

    generator_params : Params, Mapping or None
        The selected gate generator's parameters, as
        ``TrackGenConfig.generator_params`` (``None``: the flat fields above).  The
        generator-specific rules (point family, ``voronoi_*``, ``checkpoint_*``)
        are checked at ``GateGenerator`` construction, for the selected generator
        only; ``max_gates`` sees the resolved values.
    """

    generator: str = "bezier"
    device: str = "cpu"
    num_envs: int = 1

    min_gates: int = 4
    max_gates: int = 32
    gate_radius: float = 0.025
    gate_solve_iters: int = 8
    gate_width: float = 0.0
    gate_ordering: "str | None" = None

    # Point-family (bezier/hull) anchor sampler inputs.
    min_num_points: int = 9
    max_num_points: int = 13
    min_point_distance: float = 0.05
    scale: float = 1.0

    polar_num_knots: int = 12
    polar_radial_jitter: float = 0.60
    polar_angular_jitter: float = 0.30

    voronoi_num_sites: int = 256
    voronoi_site_layout: str = "void_ring"
    voronoi_control_points: int = 18
    voronoi_radial_variation: float = 0.62
    voronoi_angular_jitter: float = 0.08

    checkpoint_count: int = 12
    checkpoint_radius_min_frac: float = 0.33
    checkpoint_angle_jitter: float = 0.55

    z_profile: str = "flat"
    z_base: float = 0.0
    z_min: float = 0.0
    z_max: float = 0.0
    z_max_step: float = 0.0
    z_noise_amplitude: float = 0.0
    z_noise_harmonics: int = 3
    z_valid_grade: float = 0.0
    gate_align: str = "yaw_only"

    # --- Per-env size (roadmap PR13d): the initial value of the dynamic size ---
    size: float = 1.0

    # --- Per-generator parameters (None | Params instance | mapping of its fields) ---
    generator_params: Any = None

    on_invalid: str = "poison"

    def __post_init__(self):
        _validate_invalid_policy(self)
        if int(self.num_envs) < 1:
            raise ValueError(f"num_envs must be >= 1, got {self.num_envs!r}")
        if int(self.min_gates) < 2:
            raise ValueError(f"min_gates must be >= 2, got {self.min_gates!r}")
        if int(self.max_gates) < int(self.min_gates):
            raise ValueError(
                f"max_gates must be >= min_gates, got "
                f"{self.max_gates!r} < {self.min_gates!r}"
            )
        if float(self.gate_radius) < 0.0:
            raise ValueError(f"gate_radius must be >= 0, got {self.gate_radius!r}")
        if int(self.gate_solve_iters) < 0:
            raise ValueError(
                f"gate_solve_iters must be >= 0, got {self.gate_solve_iters!r}"
            )
        if float(self.gate_width) < 0.0:
            raise ValueError(f"gate_width must be >= 0, got {self.gate_width!r}")
        if self.gate_ordering is not None and (not isinstance(self.gate_ordering, str)
                                               or not self.gate_ordering):
            raise ValueError(f"gate_ordering must be a non-empty string (an order stage "
                             f"name) or None (the generator's default order), got "
                             f"{self.gate_ordering!r}")
        _check_generator_params(self)
        # Generator-specific rules (point family, voronoi_*, checkpoint_*) live in the
        # gate generators' Params.validate() and run at GateGenerator construction.
        if not isinstance(self.z_profile, str) or not self.z_profile:
            raise ValueError(f"z_profile must be a non-empty string (an elevation stage "
                             f"name), got {self.z_profile!r}")
        _validate_z_fields(self)
        if self.gate_align not in {"yaw_only", "full_tangent"}:
            raise ValueError(
                "gate_align must be one of {'yaw_only', 'full_tangent'}, got "
                f"{self.gate_align!r}"
            )
