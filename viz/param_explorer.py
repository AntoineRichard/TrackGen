#!/usr/bin/env python3
"""Interactive Gradio explorer for track-generation parameters.

A thin Gradio shell over a pure core (`build_config` + `render_grid`) that drives the real
pure-Warp pipeline (`TrackGenerator.generate`) and renders a grid of
tracks + yield/quality stats. Launch:  `.venv/bin/python -m viz.param_explorer`
(needs the `ui` extra: `pip install -e ".[ui]"`).

The built-in generators keep their curated control sections. Every other registered
generator (a third-party plugin) whose Params declare fields gets a section built from
its ``registry.describe(kind, name).params_schema`` (:func:`schema_controls`), and its
values reach the config as ``generator_params``. Only generators registered when
:func:`build_app` runs appear: a plugin registered later needs a new app.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import logging
import math
import os
import sys
import threading
import traceback
from typing import Any, Mapping, Sequence

_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

import matplotlib

matplotlib.use("Agg")  # headless; must precede pyplot

import matplotlib.pyplot as plt
import torch

import warp as wp

from track_gen import GateGenerator, PerEnvSeededRNG, TrackGenerator, ops, presets
from track_gen._kernels.builtin_params import (
    BezierParams,
    CheckpointGateParams,
    CheckpointParams,
    HullParams,
    PointGateParams,
    PolarGateParams,
    PolarParams,
    RepulsiveParams,
    VoronoiGateParams,
    VoronoiParams,
)
from track_gen.exec import LaunchContext
from track_gen.pipeline import PipelineSpec
from track_gen.plugin import PluginLoadError, registry
from track_gen.stages.params import GateRelaxParams, XpbdParams
from viz.plot_tracks import draw_track

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

logger = logging.getLogger("param_explorer")

# Gradio runs handlers on a thread pool, and one page load fires the track AND the gate
# handler at once. Each handler builds a fresh generator, whose first generate() captures
# its graph once on a (blocking) private stream; a concurrent readback on the legacy
# default stream (wp.array.numpy(), torch on its default stream) in another handler would
# invalidate that capture, and wp.synchronize() raises while it is open. Serialize the
# handlers' GPU work and readbacks.
_GPU_LOCK = threading.RLock()


def _gpu_serialized(fn):
    """Run ``fn`` under the explorer-wide GPU lock (see ``_GPU_LOCK``)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _GPU_LOCK:
            return fn(*args, **kwargs)
    return wrapper


def _ui_error_message(exc: Exception, context: str) -> str:
    """Log a render failure and return the message to show in the UI.

    The render handlers must keep the UI alive, but swallowing the bare ``str(exc)``
    loses the traceback and makes a genuine bug (kernel launch failure, shape
    mismatch after a refactor, renamed field) indistinguishable from a user typo.
    A ``ValueError`` is a rejected config the user can act on, so its message is
    enough; anything else is unexpected and gets its full stack logged to the
    console so it stays debuggable.
    """
    if isinstance(exc, ValueError):
        logger.warning("%s rejected input: %s", context, exc)
        return str(exc)
    logger.error("%s crashed:\n%s", context, traceback.format_exc())
    return f"internal error: {exc} (see console log)"

GATE_CONTROL_KEYS = [
    "gate_generator", "gate_ordering", "gate_width", "gate_radius", "gate_solve_iters",
    "gate_show_raw", "gate_scale", "gate_min_num_points", "gate_max_num_points",
    "gate_min_point_distance",
    "gate_polar_num_knots", "gate_polar_radial_jitter", "gate_polar_angular_jitter",
    "gate_voronoi_num_sites", "gate_voronoi_site_layout", "gate_voronoi_control_points",
    "gate_voronoi_radial_variation", "gate_voronoi_angular_jitter",
    "gate_checkpoint_count", "gate_checkpoint_radius_min_frac",
    "gate_checkpoint_angle_jitter", "gate_grid_n", "gate_seed", "gate_batch_size",
]

# The Tracks tab's fixed (curated) controls, in the order of ``build_app``'s ``controls``.
# Schema-driven plugin controls follow them (see ``_collect``).
TRACK_CONTROL_KEYS = [
    "generator", "half_width", "scale", "min_num_points", "max_num_points",
    "min_point_distance", "num_points_per_segment", "hull_displacement",
    "rad", "edgy", "handle_clamp_frac", "polar_num_knots", "polar_radial_jitter",
    "polar_angular_jitter", "voronoi_num_sites", "voronoi_site_layout",
    "voronoi_control_points", "voronoi_radial_variation", "voronoi_angular_jitter",
    "checkpoint_count", "checkpoint_radius_min_frac", "checkpoint_angle_jitter",
    "checkpoint_turn_rate", "checkpoint_steer_gain", "checkpoint_lookahead_frac",
    "checkpoint_best_of_k", "checkpoint_clip_fallback",
    "repulsive_grow_mult_min", "repulsive_grow_mult_max", "repulsive_domain_frac",
    "repulsive_domain_init_ratio", "repulsive_obstacle_count_min",
    "repulsive_obstacle_count_max", "repulsive_obstacle_radius_min_frac",
    "repulsive_obstacle_radius_max_frac", "repulsive_ratchet_rate",
    "repulsive_alpha", "repulsive_beta", "repulsive_tau",
    "repulsive_settle_iters", "repulsive_resample_every", "repulsive_stall_window",
    "repulsive_stall_area_tol",
    "spacing", "n_max", "relax_iters",
    "relax_sep_relax", "relax_spc_relax", "relax_bend_relax", "relax_margin",
    "relax_sep_every", "relax_sep_cache_slots", "relax_sep_cache_skin",
    "grid_n", "seed", "batch_size",
]


# ---------------------------------------------------------------------------------------
# Schema-driven controls for plugin generators (pure: no gradio needed)
# ---------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ControlSpec:
    """One UI control for one Params field, derived from its JSON schema.

    Pure data: :func:`build_app` turns it into a gradio component, and :meth:`cast`
    maps the component's value back to the field's Python value.

    Attributes:
        field: The Params field name (a ``generator_params`` key).
        widget: ``"dropdown"``, ``"checkbox"``, ``"slider"``, ``"number"`` or
            ``"textbox"`` (a JSON literal).
        label: ``x-ui.label``, else the field name; ``" (dynamic)"`` is appended for
            an ``x-dynamic`` field.
        value: The initial value: the schema default (its JSON text for a textbox).
        minimum: Slider lower bound (``None`` for other widgets).
        maximum: Slider upper bound (``None`` for other widgets).
        step: Slider step (``None`` for other widgets).
        choices: Dropdown choices (``None`` for other widgets).
        json_type: The schema ``"type"`` (a string, a list such as
            ``["number", "null"]``, or ``None``).
        dynamic: ``True`` for an ``x-dynamic`` field.
    """

    field: str
    widget: str
    label: str
    value: Any
    minimum: Any = None
    maximum: Any = None
    step: Any = None
    choices: "tuple | None" = None
    json_type: Any = None
    dynamic: bool = False

    def _types(self) -> tuple:
        t = self.json_type
        if t is None:
            return ()
        return tuple(t) if isinstance(t, (list, tuple)) else (t,)

    def cast(self, value):
        """The ``generator_params`` value of the component value ``value``: JSON-shaped
        (arrays stay lists, enums are their values; the library converts them by the
        field's annotation). Raises ``ValueError`` for a textbox that is not a JSON
        literal, or a value outside ``choices``."""
        types = self._types()
        if self.widget == "dropdown":
            for c in self.choices or ():
                if value == c or str(value) == str(c):
                    return c
            raise ValueError(f"{self.field}: {value!r} is not one of {list(self.choices or ())}")
        if self.widget == "checkbox":
            return bool(value)
        if self.widget in ("slider", "number"):
            if value is None:
                if "null" in types:
                    return None
                raise ValueError(f"{self.field}: a number is required")
            if "integer" in types:
                return int(round(float(value)))
            return float(value)
        # textbox: a JSON literal (a bare word is taken as a string for a string field)
        if not isinstance(value, str):
            return value
        text = value.strip()
        if not text and "null" in types:
            return None
        try:
            parsed = json.loads(text)
        except ValueError:
            if "string" in types:
                return value
            raise ValueError(f"{self.field}: expected a JSON literal, got {value!r}") from None
        if "string" in types and not isinstance(parsed, str) and parsed is not None:
            return value
        return parsed


def _ui_hint(prop: Mapping, key: str):
    ui = prop.get("x-ui")
    return ui.get(key) if isinstance(ui, Mapping) else None


def schema_controls(schema: Mapping) -> list[ControlSpec]:
    """The controls for a Params JSON schema (``SpecInfo.params_schema``), in field order.

    Widgets: an ``enum`` -> dropdown; ``boolean`` -> checkbox; an ``integer`` /
    ``number`` with both ``minimum`` and ``maximum`` -> slider (step ``x-ui.step``, else
    1 for an integer, else (max - min) / 100); any other number -> number box; anything
    else -> a textbox holding a JSON literal.
    """
    out: list[ControlSpec] = []
    for name, prop in (schema.get("properties") or {}).items():
        jtype = prop.get("type")
        types = tuple(jtype) if isinstance(jtype, (list, tuple)) else (jtype,)
        default = prop.get("default")
        dynamic = bool(prop.get("x-dynamic", False))
        label = _ui_hint(prop, "label") or name
        if dynamic:
            label = f"{label} (dynamic)"
        common = dict(field=name, label=str(label), json_type=jtype, dynamic=dynamic)
        lo, hi = prop.get("minimum"), prop.get("maximum")
        numeric = jtype in ("integer", "number")
        if "enum" in prop:
            out.append(ControlSpec(widget="dropdown", value=default,
                                   choices=tuple(prop["enum"]), **common))
        elif jtype == "boolean":
            out.append(ControlSpec(widget="checkbox", value=bool(default), **common))
        elif numeric and lo is not None and hi is not None:
            step = _ui_hint(prop, "step")
            if step is None:
                span = float(hi) - float(lo)
                step = 1 if jtype == "integer" else (span / 100.0 if span > 0 else 1.0)
            out.append(ControlSpec(widget="slider", value=default, minimum=lo, maximum=hi,
                                   step=step, **common))
        elif numeric or (len(types) == 2 and "null" in types
                         and ({"integer", "number"} & set(types))):
            out.append(ControlSpec(widget="number", value=default, **common))
        else:
            out.append(ControlSpec(widget="textbox", value=json.dumps(default), **common))
    return out


def plugin_generators(kind: str) -> list[str]:
    """The registered ``kind`` generators that get schema-driven controls: every
    non-built-in generator whose Params declare at least one field."""
    names = []
    for name in registry.available(kind):
        info = registry.describe(kind, name)
        if not info.builtin and (info.params_schema or {}).get("properties"):
            names.append(name)
    return names


def plugin_sections(kind: str) -> list[tuple[str, list[ControlSpec]]]:
    """``[(generator, controls)]`` for every :func:`plugin_generators` entry."""
    return [(name, schema_controls(registry.describe(kind, name).params_schema))
            for name in plugin_generators(kind)]


def plugin_section_visibility(generator: str,
                              sections: Sequence[tuple[str, Sequence[ControlSpec]]]
                              ) -> list[bool]:
    """Per-component visibility of the plugin sections (each section: its header, then
    its controls), visible only for the selected generator."""
    flags: list[bool] = []
    for name, specs in sections:
        flags.extend([str(generator) == name] * (1 + len(specs)))
    return flags


def plugin_control_keys(sections: Sequence[tuple[str, Sequence[ControlSpec]]]
                ) -> list[tuple[str, ControlSpec]]:
    """``[(generator, control)]`` in component order (``_collect``'s ``plugin_keys``)."""
    return [(name, spec) for name, specs in sections for spec in specs]


def _plugin_params(generator, keys: Sequence[tuple[str, ControlSpec]], values) -> "dict | None":
    """The selected generator's ``generator_params`` from the plugin control values
    (``None`` when it has no plugin controls: a built-in keeps its flat fields)."""
    params = None
    for (name, spec), value in zip(keys, values):
        if name != str(generator):
            continue
        if params is None:
            params = {}
        params[spec.field] = spec.cast(value)
    return params


def default_params() -> dict:
    """Return the Gradio explorer defaults as a params dict accepted by build_config."""
    bez = BezierParams()
    hull = HullParams()
    pol = PolarParams()
    vor = VoronoiParams()
    rep = RepulsiveParams()
    chk = CheckpointParams()
    xpbd = XpbdParams()
    return {
        "generator": "polar",
        "half_width": 0.5,
        "scale": 10.0,
        "min_num_points": bez.min_num_points,
        "max_num_points": bez.max_num_points,
        "min_point_distance": bez.min_point_distance,
        "num_points_per_segment": bez.num_points_per_segment,
        "hull_displacement": hull.hull_displacement,
        "rad": bez.rad,
        "edgy": bez.edgy,
        "handle_clamp_frac": bez.handle_clamp_frac,
        "polar_num_knots": pol.polar_num_knots,
        "polar_radial_jitter": pol.polar_radial_jitter,
        "polar_angular_jitter": pol.polar_angular_jitter,
        "voronoi_num_sites": vor.voronoi_num_sites,
        "voronoi_site_layout": vor.voronoi_site_layout,
        "voronoi_control_points": vor.voronoi_control_points,
        "voronoi_radial_variation": vor.voronoi_radial_variation,
        "voronoi_angular_jitter": vor.voronoi_angular_jitter,
        "repulsive_grow_mult_min": rep.repulsive_grow_mult_min,
        "repulsive_grow_mult_max": rep.repulsive_grow_mult_max,
        "repulsive_domain_frac": rep.repulsive_domain_frac,
        "repulsive_domain_init_ratio": rep.repulsive_domain_init_ratio,
        "repulsive_obstacle_count_min": rep.repulsive_obstacle_count_min,
        "repulsive_obstacle_count_max": rep.repulsive_obstacle_count_max,
        "repulsive_obstacle_radius_min_frac": rep.repulsive_obstacle_radius_min_frac,
        "repulsive_obstacle_radius_max_frac": rep.repulsive_obstacle_radius_max_frac,
        "repulsive_ratchet_rate": rep.repulsive_ratchet_rate,
        "repulsive_alpha": rep.repulsive_alpha,
        "repulsive_beta": rep.repulsive_beta,
        "repulsive_tau": rep.repulsive_tau,
        "repulsive_settle_iters": rep.repulsive_settle_iters,
        "repulsive_resample_every": rep.repulsive_resample_every,
        "repulsive_stall_window": rep.repulsive_stall_window,
        "repulsive_stall_area_tol": rep.repulsive_stall_area_tol,
        "checkpoint_count": chk.checkpoint_count,
        "checkpoint_radius_min_frac": chk.checkpoint_radius_min_frac,
        "checkpoint_angle_jitter": chk.checkpoint_angle_jitter,
        "checkpoint_turn_rate": chk.checkpoint_turn_rate,
        "checkpoint_steer_gain": chk.checkpoint_steer_gain,
        "checkpoint_lookahead_frac": chk.checkpoint_lookahead_frac,
        "checkpoint_best_of_k": chk.checkpoint_best_of_k,
        "checkpoint_clip_fallback": chk.checkpoint_clip_fallback,
        "num_points": 256,
        "spacing": 0.30,
        "n_max": 384,
        "relax_iters": xpbd.relax_iters,
        "relax_sep_relax": xpbd.relax_sep_relax,
        "relax_spc_relax": xpbd.relax_spc_relax,
        "relax_bend_relax": xpbd.relax_bend_relax,
        "relax_margin": xpbd.relax_margin,
        "relax_sep_every": xpbd.relax_sep_every,
        "relax_sep_cache_slots": xpbd.relax_sep_cache_slots,
        "relax_sep_cache_skin": xpbd.relax_sep_cache_skin,
        "grid_n": 4,
        "seed": 0,
        "batch_size": 2048,
    }


# Table-driven (key, cast) mapping for the repulsive-growth knobs. build_config copies each
# present key into the config kwargs with its cast; a single source of truth keeps the key
# string and cast in sync (a mistyped key would otherwise silently fall back to the default).
_REPULSIVE_BUILD_FIELDS = (
    ("repulsive_grow_mult_min", float),
    ("repulsive_grow_mult_max", float),
    ("repulsive_domain_frac", float),
    ("repulsive_domain_init_ratio", float),
    ("repulsive_obstacle_count_min", int),
    ("repulsive_obstacle_count_max", int),
    ("repulsive_obstacle_radius_min_frac", float),
    ("repulsive_obstacle_radius_max_frac", float),
    ("repulsive_ratchet_rate", float),
    ("repulsive_alpha", float),
    ("repulsive_beta", float),
    ("repulsive_tau", float),
    ("repulsive_settle_iters", int),
    ("repulsive_resample_every", int),
    ("repulsive_stall_window", int),
    ("repulsive_stall_area_tol", float),
)


def build_config(p: dict) -> PipelineSpec:
    """Map a params dict to a track PipelineSpec, clamping degenerate inputs.

    Output is always constant_spacing (the only supported mode): ``spacing`` is the
    arc-length step and ``n_max`` the per-track point cap. ``num_points`` is the
    intermediate dense-resample resolution before constant-spacing (optional; the
    preset default is used when absent). ``generator_params`` (optional) is passed
    through for plugin generators; built-in generators pack their curated flat controls
    into ``generator_params`` on the generator stage. Generator-specific rules are
    checked when the generator is built (``generate_batch``), not here.
    """
    generator = str(p.get("generator") or "bezier")
    lo = min(int(p["min_num_points"]), int(p["max_num_points"]))
    hi = max(int(p["min_num_points"]), int(p["max_num_points"]))
    grid_n = int(p["grid_n"])
    num_envs = int(p.get("batch_size", grid_n * grid_n))

    if p.get("generator_params") is not None:
        gen_params = p["generator_params"]
    elif generator == "bezier":
        gen_params = {
            "min_num_points": lo,
            "max_num_points": hi,
            "rad": float(p["rad"]),
            "edgy": float(p["edgy"]),
            "handle_clamp_frac": float(p.get("handle_clamp_frac", 0.4)),
        }
        if p.get("min_point_distance") is not None:
            gen_params["min_point_distance"] = float(p["min_point_distance"])
        if p.get("num_points_per_segment") is not None:
            gen_params["num_points_per_segment"] = int(p["num_points_per_segment"])
    elif generator == "hull":
        gen_params = {"min_num_points": lo, "max_num_points": hi}
        if p.get("min_point_distance") is not None:
            gen_params["min_point_distance"] = float(p["min_point_distance"])
        if p.get("num_points_per_segment") is not None:
            gen_params["num_points_per_segment"] = int(p["num_points_per_segment"])
        if p.get("hull_displacement") is not None:
            gen_params["hull_displacement"] = float(p["hull_displacement"])
    elif generator == "polar":
        gen_params = {}
        if p.get("num_points_per_segment") is not None:
            gen_params["num_points_per_segment"] = int(p["num_points_per_segment"])
        if p.get("polar_num_knots") is not None:
            gen_params["polar_num_knots"] = int(p["polar_num_knots"])
        if p.get("polar_radial_jitter") is not None:
            gen_params["polar_radial_jitter"] = float(p["polar_radial_jitter"])
        if p.get("polar_angular_jitter") is not None:
            gen_params["polar_angular_jitter"] = float(p["polar_angular_jitter"])
    elif generator == "voronoi":
        gen_params = {}
        if p.get("num_points_per_segment") is not None:
            gen_params["num_points_per_segment"] = int(p["num_points_per_segment"])
        if p.get("voronoi_num_sites") is not None:
            gen_params["voronoi_num_sites"] = int(p["voronoi_num_sites"])
        if p.get("voronoi_site_layout") is not None:
            gen_params["voronoi_site_layout"] = str(p["voronoi_site_layout"])
        if p.get("voronoi_control_points") is not None:
            gen_params["voronoi_control_points"] = int(p["voronoi_control_points"])
        if p.get("voronoi_radial_variation") is not None:
            gen_params["voronoi_radial_variation"] = float(p["voronoi_radial_variation"])
        if p.get("voronoi_angular_jitter") is not None:
            gen_params["voronoi_angular_jitter"] = float(p["voronoi_angular_jitter"])
    elif generator == "checkpoint":
        gen_params = {}
        if p.get("checkpoint_count") is not None:
            gen_params["checkpoint_count"] = int(p["checkpoint_count"])
        if p.get("checkpoint_radius_min_frac") is not None:
            gen_params["checkpoint_radius_min_frac"] = float(p["checkpoint_radius_min_frac"])
        if p.get("checkpoint_angle_jitter") is not None:
            gen_params["checkpoint_angle_jitter"] = float(p["checkpoint_angle_jitter"])
        if p.get("checkpoint_turn_rate") is not None:
            gen_params["checkpoint_turn_rate"] = float(p["checkpoint_turn_rate"])
        if p.get("checkpoint_steer_gain") is not None:
            gen_params["checkpoint_steer_gain"] = float(p["checkpoint_steer_gain"])
        if p.get("checkpoint_lookahead_frac") is not None:
            gen_params["checkpoint_lookahead_frac"] = float(p["checkpoint_lookahead_frac"])
        if p.get("checkpoint_best_of_k") is not None:
            gen_params["checkpoint_best_of_k"] = int(p["checkpoint_best_of_k"])
        if p.get("checkpoint_clip_fallback") is not None:
            gen_params["checkpoint_clip_fallback"] = bool(p["checkpoint_clip_fallback"])
    elif generator == "repulsive":
        gen_params = {key: cast(p[key]) for key, cast in _REPULSIVE_BUILD_FIELDS
                      if p.get(key) is not None}
    else:
        gen_params = None

    relax_params = {
        "relax_iters": int(p["relax_iters"]),
        "relax_sep_relax": float(p["relax_sep_relax"]),
        "relax_spc_relax": float(p["relax_spc_relax"]),
        "relax_bend_relax": float(p["relax_bend_relax"]),
        "relax_margin": float(p["relax_margin"]),
    }
    if p.get("relax_sep_every") is not None:
        relax_params["relax_sep_every"] = int(p["relax_sep_every"])
    if p.get("relax_sep_cache_slots") is not None:
        relax_params["relax_sep_cache_slots"] = int(p["relax_sep_cache_slots"])
    if p.get("relax_sep_cache_skin") is not None:
        relax_params["relax_sep_cache_skin"] = float(p["relax_sep_cache_skin"])

    return presets.track(
        num_envs=num_envs,
        device=DEVICE,
        generator=generator,
        generator_params=gen_params or None,
        half_width=float(p["half_width"]),
        scale=float(p["scale"]),
        num_points=(int(p["num_points"]) if p.get("num_points") is not None else 256),
        spacing=(float(p["spacing"]) if p.get("spacing") is not None else None),
        n_max=int(p["n_max"]),
        relax=("xpbd", relax_params),
    )


def n_pages(E: int, grid_n: int) -> int:
    """Return the number of pages needed to display E tracks in a grid_n×grid_n grid."""
    return max(1, math.ceil(E / (grid_n * grid_n)))


def generate_batch(p: dict):
    """Generate a full batch of tracks (batch_size envs). Returns the Track object."""
    wp.init()
    spec = build_config(p)
    E = spec.batch.num_envs
    rng = PerEnvSeededRNG(seeds=int(p["seed"]), num_envs=E, device=DEVICE)
    gen = TrackGenerator(spec, rng)
    return gen.generate(E)


def _track_num_envs(track) -> int:
    """Return E (number of envs) from a Track regardless of whether fields are wp.array or Tensor."""
    v = track.valid
    if isinstance(v, torch.Tensor):
        return v.shape[0]
    # wp.array: valid is [E] int32/bool
    return wp.to_torch(v).shape[0]


def render_page(track, page: int, grid_n: int):
    """Draw a grid_n×grid_n window of the cached Track starting at page*grid_n**2.

    Returns a matplotlib Figure with grid_n**2 axes. Cells beyond the batch are left blank.
    """
    E = _track_num_envs(track)
    np_ = n_pages(E, grid_n)
    start = page * grid_n * grid_n
    fig, axes = plt.subplots(grid_n, grid_n, figsize=(2.1 * grid_n, 2.1 * grid_n))
    axes = axes.flatten() if grid_n > 1 else [axes]
    for k, ax in enumerate(axes):
        idx = start + k
        if idx < E:
            draw_track(ax, track, idx)
        else:
            ax.axis("off")
    fig.suptitle(f"{grid_n}x{grid_n}  ·  page {page + 1}/{np_}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def _to_torch_track(track):
    """Convert a wp.array Track to plain torch tensors for stats computation.

    Returns a namespace with:
      valid:  [E] bool
      count:  [E] int32
      length: [E] float32
      outer:  [E, N_max, 3] float32 (z = 0)
      center: [E, N_max, 3] float32 (z = 0)
    Handles both wp.array (new) and torch.Tensor (oracle/legacy) tracks.
    """
    import types as _types
    ns = _types.SimpleNamespace()
    if isinstance(track.valid, torch.Tensor):
        ns.valid = track.valid.bool()
        ns.count = track.count
        ns.length = track.length
        ns.outer = track.outer
        ns.center = track.center
        return ns
    # wp.array: valid/count/length are [E]; center/outer are flat [E*N_max] vec3f.
    ns.valid = wp.to_torch(track.valid).bool()
    ns.count = wp.to_torch(track.count)
    ns.length = wp.to_torch(track.length)
    E = ns.valid.shape[0]
    N_max = track.center.shape[0] // E
    ns.outer = wp.to_torch(track.outer).view(E, N_max, 3)
    ns.center = wp.to_torch(track.center).view(E, N_max, 3)
    return ns


def _estimate_half_width(outer, center, valid) -> float:
    """Median half-width over VALID envs only. Index 0 is real (count>=1) for valid envs;
    including invalid (count==0, fully NaN-padded) envs would NaN-poison the median."""
    d = torch.linalg.norm(outer[valid, 0] - center[valid, 0], dim=-1)
    return float(d.median())


def _stats(track) -> dict:
    """Aggregate readout over the batch (means taken over valid tracks).

    Output is always constant_spacing: ``count`` is the per-track real-point count and
    VARIES per env, so the reported ``count`` is the mean over valid tracks.
    """
    t = _to_torch_track(track)
    valid = t.valid
    n = int(valid.sum())
    if n == 0:
        return {"yield": 0.0, "n_valid": 0, "mean_len": float("nan"),
                "mean_thickness": float("nan"), "count": 0.0}
    # half-width from the first REAL point of each VALID env (invalid envs have count==0
    # and are fully NaN-padded, which would NaN-poison the median). n > 0 here, so non-empty.
    hw = _estimate_half_width(t.outer, t.center, valid)
    cnt = t.count.clamp_min(1)
    band = (2.0 * hw / (t.length / cnt.float()).clamp_min(1e-9)).round().to(torch.int32).clamp_min(1)
    # thickness: the public op (the validity gate's kernel) on the xy projection.
    E, n_max, _ = t.center.shape
    dev = str(t.center.device)
    pf = wp.from_torch(t.center[..., :2].reshape(E * n_max, 2).contiguous(), dtype=wp.vec2f)
    band_wp = wp.from_torch(band.contiguous(), dtype=wp.int32)
    cnt_wp = wp.from_torch(t.count.to(torch.int32).contiguous(), dtype=wp.int32)
    out_wp = wp.zeros(E, dtype=wp.float32, device=dev)
    ops.thickness(LaunchContext.for_call(dev), pf, n_max, band_wp, out_wp, count=cnt_wp)
    # A blocking readback (the explorer's GPU work is serialized by _GPU_LOCK, so no
    # capture is open on the device while it runs).
    th = torch.from_numpy(out_wp.numpy()).to(valid.device)
    return {
        "yield": float(valid.float().mean()),
        "n_valid": n,
        "mean_len": float(t.length[valid].mean()),
        "mean_thickness": float(th[valid].mean()),
        "count": float(t.count[valid].float().mean()),
    }


@_gpu_serialized
def render_grid(p: dict):
    """Generate a batch, draw page 0, compute stats over the full batch. Returns (Figure, stats dict).
    Any pipeline error is caught and returned as a small error figure + an 'error' stat."""
    try:
        track = generate_batch(p)
        fig = render_page(track, 0, int(p["grid_n"]))
        st = _stats(track)
        return fig, st
    except Exception as exc:  # keep the UI alive; full traceback is logged
        msg = _ui_error_message(exc, "track render")
        fig = plt.figure(figsize=(5, 3))
        fig.text(0.5, 0.5, f"error: {msg}", ha="center", va="center", fontsize=9, color="red", wrap=True)
        return fig, {"error": msg, "yield": 0.0, "n_valid": 0, "mean_len": float("nan"),
                     "mean_thickness": float("nan"), "count": 0}


def default_gate_params() -> dict:
    pt = PointGateParams()
    pol = PolarGateParams()
    vor = VoronoiGateParams()
    chk = CheckpointGateParams()
    rel = GateRelaxParams()
    return {
        "gate_generator": "bezier",
        "gate_ordering": gate_default_ordering("bezier"),
        "gate_width": 0.05,
        "gate_radius": rel.gate_radius,
        "gate_solve_iters": rel.gate_solve_iters,
        "gate_show_raw": False,
        "gate_scale": 1.0,
        "gate_min_num_points": pt.min_num_points,
        "gate_max_num_points": pt.max_num_points,
        "gate_min_point_distance": pt.min_point_distance,
        "gate_polar_num_knots": pol.polar_num_knots,
        "gate_polar_radial_jitter": pol.polar_radial_jitter,
        "gate_polar_angular_jitter": pol.polar_angular_jitter,
        "gate_voronoi_num_sites": vor.voronoi_num_sites,
        "gate_voronoi_site_layout": vor.voronoi_site_layout,
        "gate_voronoi_control_points": vor.voronoi_control_points,
        "gate_voronoi_radial_variation": vor.voronoi_radial_variation,
        "gate_voronoi_angular_jitter": vor.voronoi_angular_jitter,
        "gate_checkpoint_count": chk.checkpoint_count,
        "gate_checkpoint_radius_min_frac": chk.checkpoint_radius_min_frac,
        "gate_checkpoint_angle_jitter": chk.checkpoint_angle_jitter,
        "gate_grid_n": 4,
        "gate_seed": 0,
        "gate_batch_size": 256,
    }


def gate_supported_orderings(generator: str) -> list[str]:
    """The orders gate generator ``generator`` supports: the built-ins first, in
    ``("ccw", "raw", "random_pairs")`` order, then plugin orders sorted (roadmap PR11:
    any registered order stage the generator does not exclude)."""
    try:
        supported = registry.describe("gate_generator", str(generator)).supported_orderings
    except (ValueError, PluginLoadError) as exc:
        logger.warning("gate ordering lookup failed for %r: %s", generator, exc)
        supported = ["ccw"]
    builtin = ("ccw", "raw", "random_pairs")
    ordered = [name for name in builtin if name in supported]
    ordered += sorted(name for name in supported if name not in builtin)
    return ordered or ["ccw"]


def gate_default_ordering(generator: str) -> str:
    """The order ``presets.gates(order=None)`` resolves to for gate generator
    ``generator``: its preferred order when it supports it, else ``"ccw"`` when it
    supports it, else its first supported order."""
    try:
        info = registry.describe("gate_generator", str(generator))
    except (ValueError, PluginLoadError) as exc:
        logger.warning("gate ordering lookup failed for %r: %s", generator, exc)
        return "ccw"
    supported = sorted(info.supported_orderings)
    preferred = dict(info.preferred or {}).get("order")
    if preferred in supported:
        return preferred
    if "ccw" in supported or not supported:
        return "ccw"
    return supported[0]


def gate_visible_sections(generator: str) -> dict[str, bool]:
    name = str(generator)
    return {
        "point": name in {"bezier", "hull"},
        "polar": name == "polar",
        "voronoi": name == "voronoi",
        "checkpoint": name == "checkpoint",
    }


def track_visible_sections(generator: str) -> dict[str, bool]:
    name = str(generator)
    point = name in {"bezier", "hull"}
    return {
        "sampling": point,
        "smoothing": name in {"bezier", "hull", "polar", "voronoi"},
        "bezier": name == "bezier",
        "hull": name == "hull",
        "polar": name == "polar",
        "voronoi": name == "voronoi",
        "checkpoint": name == "checkpoint",
        "repulsive": name == "repulsive",
    }


# Ordered (section, component_count) segments for the Tracks tab's generator-specific
# controls. Single source of truth shared by the build-time visibility flags, the
# generator.change handler, and the build-time length guard. Each section contributes
# its header markdown plus its controls, in the SAME order as ``track_mode_outputs``.
TRACK_MODE_SECTION_SIZES = (
    ("sampling", 4), ("smoothing", 2), ("bezier", 4), ("hull", 2),
    ("polar", 4), ("voronoi", 6), ("checkpoint", 9), ("repulsive", 17),
)


def track_mode_visibility(generator: str) -> list[bool]:
    """Per-output visibility flags for the track generator-specific components,
    ordered to match ``track_mode_outputs``."""
    sections = track_visible_sections(generator)
    flags: list[bool] = []
    for key, count in TRACK_MODE_SECTION_SIZES:
        flags.extend([sections[key]] * count)
    return flags


def _spec_stage_param(spec: PipelineSpec, kind: str, field: str, default: float = 0.0) -> float:
    for ref in spec.stages:
        if ref.kind == kind:
            params = ref.params
            if isinstance(params, Mapping) and field in params:
                return float(params[field])
            if params is not None and hasattr(params, field):
                return float(getattr(params, field))
    return float(default)


def _gate_radius(spec: PipelineSpec) -> float:
    return _spec_stage_param(spec, "validity", "gate_radius", 0.0)


def _gate_width(spec: PipelineSpec) -> float:
    return _spec_stage_param(spec, "gate_frames", "gate_width", 0.0)


def build_gate_config(p: dict) -> PipelineSpec:
    """Map a gate params dict to a gate PipelineSpec.

    The gate counts of the curated built-ins are derived from their knobs; any other
    generator gets the generic ``[2, max(2, gate_max_num_points)]`` range.
    ``gate_generator_params`` (optional) is passed through as ``generator_params``
    (a plugin's schema-driven controls).
    """
    generator = str(p["gate_generator"])
    min_points = min(int(p["gate_min_num_points"]), int(p["gate_max_num_points"]))
    max_points = max(int(p["gate_min_num_points"]), int(p["gate_max_num_points"]))
    polar_knots = max(4, int(p["gate_polar_num_knots"]))
    vor_control = max(3, int(p["gate_voronoi_control_points"]))
    checkpoint_count = max(3, int(p["gate_checkpoint_count"]))
    if generator in {"bezier", "hull"}:
        min_gates = max(2, min_points)
        max_gates = max(min_gates, max_points)
    elif generator == "polar":
        min_gates = polar_knots
        max_gates = polar_knots
    elif generator == "voronoi":
        min_gates = vor_control
        max_gates = vor_control
    elif generator == "checkpoint":
        min_gates = checkpoint_count
        max_gates = checkpoint_count
    else:
        min_gates = 2
        max_gates = max(2, max_points)
    radius = float(p["gate_radius"])
    supported_orderings = gate_supported_orderings(generator)
    ordering = p.get("gate_ordering")
    if ordering is None or str(ordering) not in supported_orderings:
        ordering = gate_default_ordering(generator)
    ordering = str(ordering)

    if p.get("gate_generator_params") is not None:
        gen_params = p["gate_generator_params"]
    elif generator in {"bezier", "hull"}:
        gen_params = {
            "min_num_points": min_points,
            "max_num_points": max_points,
            "min_point_distance": float(p["gate_min_point_distance"]),
        }
    elif generator == "polar":
        gen_params = {
            "polar_num_knots": polar_knots,
            "polar_radial_jitter": float(p["gate_polar_radial_jitter"]),
            "polar_angular_jitter": float(p["gate_polar_angular_jitter"]),
        }
    elif generator == "voronoi":
        gen_params = {
            "voronoi_num_sites": max(vor_control, int(p["gate_voronoi_num_sites"])),
            "voronoi_site_layout": str(p["gate_voronoi_site_layout"]),
            "voronoi_control_points": vor_control,
            "voronoi_radial_variation": float(p["gate_voronoi_radial_variation"]),
            "voronoi_angular_jitter": float(p["gate_voronoi_angular_jitter"]),
        }
    elif generator == "checkpoint":
        gen_params = {
            "checkpoint_count": checkpoint_count,
            "checkpoint_radius_min_frac": float(p["gate_checkpoint_radius_min_frac"]),
            "checkpoint_angle_jitter": float(p["gate_checkpoint_angle_jitter"]),
        }
    else:
        gen_params = None

    return presets.gates(
        num_envs=int(p.get("gate_batch_size", int(p["gate_grid_n"]) ** 2)),
        device=DEVICE,
        generator=generator,
        generator_params=gen_params,
        order=ordering,
        min_gates=min_gates,
        max_gates=max_gates,
        gate_width=float(p["gate_width"]),
        gate_radius=max(0.0, radius),
        gate_solve_iters=(0 if bool(p.get("gate_show_raw", False)) else int(p["gate_solve_iters"])),
        scale=float(p["gate_scale"]),
    )


def _gate_center_target(spec: PipelineSpec) -> float:
    """The validity gate's minimum gate-center distance: ``2 * gate_radius``."""
    return 2.0 * _gate_radius(spec)


def generate_gate_batch(p: dict):
    wp.init()
    spec = build_gate_config(p)
    E = spec.batch.num_envs
    rng = PerEnvSeededRNG(seeds=int(p["gate_seed"]), num_envs=E, device=DEVICE)
    gen = GateGenerator(spec, rng)
    return gen.generate(E), spec


def _gate_tensors(gates):
    import types as _types
    ns = _types.SimpleNamespace()
    ns.valid = wp.to_torch(gates.valid).bool()
    ns.count = wp.to_torch(gates.count)
    E = ns.valid.shape[0]
    G = gates.position.shape[0] // E
    ns.position = wp.to_torch(gates.position).view(E, G, 3)
    ns.tangent = wp.to_torch(gates.tangent).view(E, G, 3)
    ns.left = wp.to_torch(gates.left).view(E, G, 3)
    ns.right = wp.to_torch(gates.right).view(E, G, 3)
    return ns


def _nice_scale_length(span: float) -> float:
    if span <= 0.0 or not math.isfinite(span):
        return 1.0
    raw = span / 4.0
    exp = math.floor(math.log10(raw))
    base = raw / (10.0 ** exp)
    if base < 2.0:
        nice = 1.0
    elif base < 5.0:
        nice = 2.0
    else:
        nice = 5.0
    return nice * (10.0 ** exp)


def _draw_gate_sequence(ax, gt, spec: PipelineSpec, e: int) -> None:
    c = int(gt.count[e].item())
    valid = bool(gt.valid[e].item())
    # xy projection: gate buffers are vec3f (z = 0 in the planar pipeline).
    pos = gt.position[e, :c, :2].detach().cpu()
    tangent = gt.tangent[e, :c, :2].detach().cpu()
    left = gt.left[e, :c, :2].detach().cpu()
    right = gt.right[e, :c, :2].detach().cpu()
    finite = torch.isfinite(pos).all(dim=-1)
    pos = pos[finite]
    tangent = tangent[finite]
    left = left[finite]
    right = right[finite]

    if pos.shape[0] >= 2:
        path = torch.cat([pos, pos[:1]], dim=0) if pos.shape[0] > 2 else pos
        ax.plot(path[:, 0], path[:, 1], color="0.25", lw=0.7, ls="--", alpha=0.55, zorder=1)
    if pos.shape[0] > 0:
        ax.scatter(pos[:, 0], pos[:, 1], s=14, color="#111827", zorder=4)
        if tangent.shape[0] == pos.shape[0]:
            ax.quiver(pos[:, 0], pos[:, 1], tangent[:, 0], tangent[:, 1], angles="xy",
                      scale_units="xy", scale=14, width=0.004, color="#f97316", alpha=0.75,
                      zorder=3)
    if left.shape[0] == right.shape[0] == pos.shape[0]:
        for li, ri in zip(left, right):
            ax.plot([li[0], ri[0]], [li[1], ri[1]], color="#2563eb", lw=1.2, zorder=2)
    radius = _gate_radius(spec)
    width = _gate_width(spec)
    if radius > 0.0:
        for pnt in pos:
            ax.add_patch(plt.Circle((float(pnt[0]), float(pnt[1])), radius, fill=False,
                                    color="#64748b", lw=0.7, alpha=0.75, zorder=0))

    if pos.shape[0] > 0:
        all_pts = pos
        if left.shape[0] == right.shape[0] == pos.shape[0]:
            all_pts = torch.cat([pos, left, right], dim=0)
        xmin, ymin = all_pts.min(dim=0).values.tolist()
        xmax, ymax = all_pts.max(dim=0).values.tolist()
        span = max(xmax - xmin, ymax - ymin, 1.0e-3)
        pad = 0.22 * span + max(radius, width * 0.5)
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        ax.set_xlim(cx - 0.5 * span - pad, cx + 0.5 * span + pad)
        ax.set_ylim(cy - 0.5 * span - pad, cy + 0.5 * span + pad)
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        bar = _nice_scale_length(max(x1 - x0, y1 - y0))
        sx = x0 + 0.07 * (x1 - x0)
        sy = y0 + 0.07 * (y1 - y0)
        ax.plot([sx, sx + bar], [sy, sy], color="#111827", lw=1.1, zorder=6)
        ax.text(sx, sy, f" {bar:g} m", fontsize=4.8, va="bottom", ha="left",
                color="#111827", zorder=6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#d1d5db")
        spine.set_linewidth(0.6)
    ax.set_title(f"env {e} · n={c}{'' if valid else ' · INVALID'}",
                 fontsize=6.5, color=("#111827" if valid else "#dc2626"), pad=2)


def _gate_num_envs(gates) -> int:
    return wp.to_torch(gates.valid).shape[0]


def render_gate_page(gates, spec: PipelineSpec, page: int, grid_n: int):
    E = _gate_num_envs(gates)
    np_ = n_pages(E, grid_n)
    start = page * grid_n * grid_n
    gt = _gate_tensors(gates)
    fig, axes = plt.subplots(grid_n, grid_n, figsize=(2.1 * grid_n, 2.1 * grid_n))
    axes = axes.flatten() if grid_n > 1 else [axes]
    for k, ax in enumerate(axes):
        idx = start + k
        if idx < E:
            _draw_gate_sequence(ax, gt, spec, idx)
        else:
            ax.axis("off")
    fig.suptitle(f"gate sequences {grid_n}x{grid_n}  ·  page {page + 1}/{np_}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def _gate_stats(gates, spec: PipelineSpec) -> dict:
    gt = _gate_tensors(gates)
    valid = gt.valid
    n_valid = int(valid.sum().item())
    # Vectorized min pairwise center distance across the whole batch: one cdist over
    # the [E, G, G] gate grid with non-finite (NaN-padded past count) slots and the
    # self-pairs masked to +inf, then a single host sync. Avoids the per-env
    # .item()/pdist loop, which issued thousands of device syncs at large batch sizes.
    pos = gt.position
    finite = torch.isfinite(pos).all(dim=-1)
    safe = torch.where(finite.unsqueeze(-1), pos, torch.zeros_like(pos))
    dmat = torch.cdist(safe, safe)
    pair_ok = finite.unsqueeze(1) & finite.unsqueeze(2)
    pair_ok = pair_ok & ~torch.eye(pos.shape[1], dtype=torch.bool, device=pos.device)
    dmat = torch.where(pair_ok, dmat, torch.full_like(dmat, float("inf")))
    per_env_min = dmat.flatten(1).min(dim=1).values
    per_env_min = per_env_min[torch.isfinite(per_env_min)]
    min_dist = float(per_env_min.min().item()) if per_env_min.numel() else float("nan")
    counts = gt.count.float()
    return {
        "yield": float(valid.float().mean().item()),
        "n_valid": n_valid,
        "n_invalid": int((~valid).sum().item()),
        "mean_count": float(counts[valid].mean().item()) if n_valid else 0.0,
        "min_center_distance": min_dist,
        "target_center_distance": _gate_center_target(spec),
    }


@_gpu_serialized
def render_gate_grid(p: dict):
    try:
        gates, cfg = generate_gate_batch(p)
        fig = render_gate_page(gates, cfg, 0, int(p["gate_grid_n"]))
        return fig, _gate_stats(gates, cfg)
    except Exception as exc:  # keep the UI alive; full traceback is logged
        msg = _ui_error_message(exc, "gate render")
        fig = plt.figure(figsize=(5, 3))
        fig.text(0.5, 0.5, f"error: {msg}", ha="center", va="center", fontsize=9,
                 color="red", wrap=True)
        return fig, {"error": msg, "yield": 0.0, "n_valid": 0, "n_invalid": 0,
                     "mean_count": 0.0, "min_center_distance": float("nan"),
                     "target_center_distance": float("nan")}


def _collect_gate(*vals, plugin_keys: Sequence[tuple[str, ControlSpec]] = ()) -> dict:
    """The gate params dict of the Gates tab's values: the fixed controls
    (``GATE_CONTROL_KEYS``), then one value per ``plugin_keys`` entry; the selected
    generator's plugin values become ``p["gate_generator_params"]``."""
    n = len(GATE_CONTROL_KEYS)
    if len(vals) != n + len(plugin_keys):
        raise ValueError(
            f"expected {n + len(plugin_keys)} gate controls, got {len(vals)}"
        )
    p = dict(zip(GATE_CONTROL_KEYS, vals[:n]))
    p["gate_generator_params"] = _plugin_params(p["gate_generator"], plugin_keys, vals[n:])
    return p


def _gate_stats_md(st: dict) -> str:
    if "error" in st:
        return f"**error:** {st['error']}"
    min_dist = st["min_center_distance"]
    min_txt = "nan" if math.isnan(min_dist) else f"{min_dist:.3f}"
    return (f"**valid yield: {st['yield'] * 100:.0f}%**  ·  {st['n_valid']} valid  ·  "
            f"{st['n_invalid']} invalid  ·  mean gates {st['mean_count']:.1f}  ·  "
            f"min center distance {min_txt} / target {st['target_center_distance']:.3f}")


def _collect(*vals, plugin_keys: Sequence[tuple[str, ControlSpec]] = ()) -> dict:
    """The params dict of the Tracks tab's values: the fixed controls
    (``TRACK_CONTROL_KEYS``), then one value per ``plugin_keys`` entry
    (``(generator, ControlSpec)``, see :func:`plugin_control_keys`). Only the selected
    generator's plugin values are kept, as ``p["generator_params"]`` (``None`` for a
    generator without plugin controls)."""
    n = len(TRACK_CONTROL_KEYS)
    if len(vals) != n + len(plugin_keys):
        raise ValueError(f"expected {n + len(plugin_keys)} track controls, got {len(vals)}")
    p = dict(zip(TRACK_CONTROL_KEYS, vals[:n]))
    p["generator_params"] = _plugin_params(p["generator"], plugin_keys, vals[n:])
    return p


def _stats_md(st: dict) -> str:
    if "error" in st:
        return f"**error:** {st['error']}"
    return (f"**valid yield: {st['yield'] * 100:.0f}%**  ·  {st['n_valid']} valid  ·  "
            f"mean length {st['mean_len']:.1f} m  ·  mean thickness {st['mean_thickness']:.3f} m  ·  "
            f"mean count {st['count']:.0f}")


def _schema_component(gr, spec: ControlSpec, visible: bool):
    """The gradio component of a :class:`ControlSpec`."""
    if spec.widget == "dropdown":
        return gr.Dropdown(list(spec.choices or ()), value=spec.value, label=spec.label,
                           visible=visible)
    if spec.widget == "checkbox":
        return gr.Checkbox(value=bool(spec.value), label=spec.label, visible=visible)
    if spec.widget == "slider":
        return gr.Slider(spec.minimum, spec.maximum, value=spec.value, step=spec.step,
                         label=spec.label, visible=visible)
    if spec.widget == "number":
        integer = "integer" in spec._types()
        return gr.Number(value=spec.value, precision=0 if integer else None,
                         label=spec.label, visible=visible)
    return gr.Textbox(value=spec.value, label=spec.label, placeholder="a JSON literal",
                      visible=visible)


def _plugin_components(gr, sections, selected: str) -> list:
    """Build every plugin section (a ``### `name` parameters`` header, then its
    controls; only the selected generator's is visible). Returns the components in
    :func:`plugin_section_visibility` order; the controls are every non-header entry."""
    comps = []
    for name, specs in sections:
        visible = str(selected) == name
        comps.append(gr.Markdown(f"### `{name}` parameters", visible=visible))
        comps.extend(_schema_component(gr, spec, visible) for spec in specs)
    return comps


def _plugin_controls(comps: list, sections) -> list:
    """The control components of :func:`_plugin_components`' output (headers dropped)."""
    out, i = [], 0
    for _name, specs in sections:
        out.extend(comps[i + 1:i + 1 + len(specs)])
        i += 1 + len(specs)
    return out


def _auto_update_event(gr, component):
    """The event that re-renders on a control change: a slider's release, a textbox's
    submit (not every keystroke of a JSON literal), else change."""
    if hasattr(component, "release"):
        return component.release
    if isinstance(component, gr.Textbox):
        return component.submit
    return component.change


def build_app():
    """Build the Gradio Blocks UI (does not launch). Requires the `ui` extra.

    Plugin generators (:func:`plugin_generators`) registered when this runs get a
    schema-driven section in the Tracks / Gates tab; a plugin registered afterwards
    does not appear until the app is rebuilt.
    """
    import gradio as gr

    defaults = default_params()
    gate_defaults = default_gate_params()
    track_sections = plugin_sections("generator")
    gate_sections = plugin_sections("gate_generator")
    track_plugin_keys = plugin_control_keys(track_sections)
    gate_plugin_keys = plugin_control_keys(gate_sections)

    with gr.Blocks(title="Track-gen parameter explorer") as app:
        gr.Markdown("## Track-gen parameter explorer")
        with gr.Tabs():
            with gr.Tab("Tracks"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Centerline generator")
                        available_generators = [
                            n for n in registry.available("generator")
                            if registry.describe("generator", n).seeded]
                        generator_default = defaults["generator"] if defaults["generator"] in available_generators else "bezier"
                        generator = gr.Dropdown(available_generators, value=generator_default,
                                                label="generator method")
                        track_mode_visible = track_visible_sections(generator_default)
                        gr.Markdown("### Regime")
                        half_width = gr.Slider(0.05, 1.0, value=defaults["half_width"], step=0.01, label="half_width (m)")
                        scale = gr.Slider(1.0, 20.0, value=defaults["scale"], step=0.5, label="scale (box)")
                        sampling_md = gr.Markdown("### Sampling (point-family)",
                                                  visible=track_mode_visible["sampling"])
                        min_np = gr.Slider(5, 20, value=defaults["min_num_points"], step=1,
                                           label="min corners", visible=track_mode_visible["sampling"])
                        max_np = gr.Slider(5, 20, value=defaults["max_num_points"], step=1,
                                           label="max corners", visible=track_mode_visible["sampling"])
                        min_dist = gr.Slider(0.02, 0.20, value=defaults["min_point_distance"], step=0.005,
                                             label="min_point_distance (sampling spread)",
                                             visible=track_mode_visible["sampling"])
                        smoothing_md = gr.Markdown("### Curve smoothing",
                                                   visible=track_mode_visible["smoothing"])
                        samples_per_seg = gr.Slider(8, 60, value=defaults["num_points_per_segment"], step=1,
                                                    label="num_points_per_segment (generator smoothing samples)",
                                                    visible=track_mode_visible["smoothing"])
                        bezier_md = gr.Markdown("### Bezier controls", visible=track_mode_visible["bezier"])
                        rad = gr.Slider(0.0, 0.6, value=defaults["rad"], step=0.01, label="rad (roundness)",
                                        visible=track_mode_visible["bezier"])
                        edgy = gr.Slider(0.0, 1.0, value=defaults["edgy"], step=0.05, label="edgy",
                                         visible=track_mode_visible["bezier"])
                        handle_clamp = gr.Slider(0.0, 1.0, value=defaults["handle_clamp_frac"], step=0.01,
                                                 label="handle_clamp_frac (overshoot<->roundness)",
                                                 visible=track_mode_visible["bezier"])
                        hull_md = gr.Markdown("### Hull controls", visible=track_mode_visible["hull"])
                        hull_disp = gr.Slider(0.0, 0.8, value=defaults["hull_displacement"], step=0.01,
                                              label="hull_displacement (hull midpoint displacement)",
                                              visible=track_mode_visible["hull"])
                        polar_md = gr.Markdown("### Polar knot spline", visible=track_mode_visible["polar"])
                        polar_knots = gr.Slider(4, 24, value=defaults["polar_num_knots"], step=1,
                                                label="polar knots", visible=track_mode_visible["polar"])
                        polar_radial = gr.Slider(0.0, 0.85, value=defaults["polar_radial_jitter"], step=0.01,
                                                 label="polar radial jitter", visible=track_mode_visible["polar"])
                        polar_angular = gr.Slider(0.0, 0.45, value=defaults["polar_angular_jitter"], step=0.01,
                                                  label="polar angular jitter", visible=track_mode_visible["polar"])
                        vor_md = gr.Markdown("### Voronoi graph cycle", visible=track_mode_visible["voronoi"])
                        vor_sites = gr.Slider(32, 512, value=defaults["voronoi_num_sites"], step=16,
                                              label="voronoi sites", visible=track_mode_visible["voronoi"])
                        vor_layout = gr.Dropdown(["void_ring", "ring", "clustered", "mixed"],
                                                 value=defaults["voronoi_site_layout"],
                                                 label="voronoi site layout", visible=track_mode_visible["voronoi"])
                        vor_control = gr.Slider(6, 32, value=defaults["voronoi_control_points"], step=1,
                                                label="voronoi control points", visible=track_mode_visible["voronoi"])
                        vor_radial = gr.Slider(0.0, 0.85, value=defaults["voronoi_radial_variation"], step=0.01,
                                               label="voronoi radial variation", visible=track_mode_visible["voronoi"])
                        vor_angular = gr.Slider(0.0, 0.25, value=defaults["voronoi_angular_jitter"], step=0.01,
                                                label="voronoi angular jitter", visible=track_mode_visible["voronoi"])
                        checkpoint_md = gr.Markdown("### Checkpoint steering", visible=track_mode_visible["checkpoint"])
                        checkpoint_count = gr.Slider(4, 24, value=defaults["checkpoint_count"], step=1,
                                                     label="checkpoint_count (radial waypoints)",
                                                     visible=track_mode_visible["checkpoint"])
                        checkpoint_radius_min_frac = gr.Slider(0.1, 0.9, value=defaults["checkpoint_radius_min_frac"],
                                                               step=0.01, label="checkpoint_radius_min_frac",
                                                               visible=track_mode_visible["checkpoint"])
                        checkpoint_angle_jitter = gr.Slider(0.0, 0.9, value=defaults["checkpoint_angle_jitter"],
                                                            step=0.01, label="checkpoint_angle_jitter",
                                                            visible=track_mode_visible["checkpoint"])
                        checkpoint_turn_rate = gr.Slider(0.1, 1.0, value=defaults["checkpoint_turn_rate"],
                                                         step=0.01, label="checkpoint_turn_rate",
                                                         visible=track_mode_visible["checkpoint"])
                        checkpoint_steer_gain = gr.Slider(0.1, 1.0, value=defaults["checkpoint_steer_gain"],
                                                          step=0.01, label="checkpoint_steer_gain",
                                                          visible=track_mode_visible["checkpoint"])
                        checkpoint_lookahead_frac = gr.Slider(0.05, 0.4, value=defaults["checkpoint_lookahead_frac"],
                                                              step=0.01, label="checkpoint_lookahead_frac",
                                                              visible=track_mode_visible["checkpoint"])
                        checkpoint_best_of_k = gr.Slider(1, 8, value=defaults["checkpoint_best_of_k"], step=1,
                                                         label="checkpoint_best_of_k (candidates)",
                                                         visible=track_mode_visible["checkpoint"])
                        checkpoint_clip_fallback = gr.Checkbox(value=defaults["checkpoint_clip_fallback"],
                                                               label="checkpoint_clip_fallback (single-crossing rescue)",
                                                               visible=track_mode_visible["checkpoint"])
                        repulsive_md = gr.Markdown(
                            "### Repulsive growth (host-driven, ~1000x slower than bezier)",
                            visible=track_mode_visible["repulsive"])
                        rep_grow_min = gr.Slider(1.0, 10.0, value=defaults["repulsive_grow_mult_min"], step=0.1,
                                                 label="repulsive_grow_mult_min (target-perimeter multiplier, low)",
                                                 visible=track_mode_visible["repulsive"])
                        rep_grow_max = gr.Slider(1.1, 10.0, value=defaults["repulsive_grow_mult_max"], step=0.1,
                                                 label="repulsive_grow_mult_max (target-perimeter multiplier, high; must exceed 1)",
                                                 visible=track_mode_visible["repulsive"])
                        rep_domain_frac = gr.Slider(0.10, 0.60, value=defaults["repulsive_domain_frac"], step=0.01,
                                                    label="repulsive_domain_frac (domain radius / world scale)",
                                                    visible=track_mode_visible["repulsive"])
                        rep_domain_init_ratio = gr.Slider(1.5, 8.0, value=defaults["repulsive_domain_init_ratio"],
                                                          step=0.1, label="repulsive_domain_init_ratio (r_dom / r_init)",
                                                          visible=track_mode_visible["repulsive"])
                        rep_obs_count_min = gr.Slider(1, 20, value=defaults["repulsive_obstacle_count_min"], step=1,
                                                      label="repulsive_obstacle_count_min",
                                                      visible=track_mode_visible["repulsive"])
                        rep_obs_count_max = gr.Slider(1, 30, value=defaults["repulsive_obstacle_count_max"], step=1,
                                                      label="repulsive_obstacle_count_max",
                                                      visible=track_mode_visible["repulsive"])
                        rep_obs_rad_min = gr.Slider(0.005, 0.10, value=defaults["repulsive_obstacle_radius_min_frac"],
                                                    step=0.005, label="repulsive_obstacle_radius_min_frac",
                                                    visible=track_mode_visible["repulsive"])
                        rep_obs_rad_max = gr.Slider(0.005, 0.15, value=defaults["repulsive_obstacle_radius_max_frac"],
                                                    step=0.005, label="repulsive_obstacle_radius_max_frac",
                                                    visible=track_mode_visible["repulsive"])
                        rep_ratchet = gr.Slider(0.002, 0.020, value=defaults["repulsive_ratchet_rate"], step=0.001,
                                                label="repulsive_ratchet_rate (per-iter length growth)",
                                                visible=track_mode_visible["repulsive"])
                        rep_alpha = gr.Slider(0.5, 6.0, value=defaults["repulsive_alpha"], step=0.1,
                                             label="repulsive_alpha (TP energy exponent)",
                                             visible=track_mode_visible["repulsive"])
                        rep_beta = gr.Slider(1.0, 12.0, value=defaults["repulsive_beta"], step=0.1,
                                            label="repulsive_beta (TP energy exponent)",
                                            visible=track_mode_visible["repulsive"])
                        rep_tau = gr.Slider(0.05, 1.0, value=defaults["repulsive_tau"], step=0.01,
                                           label="repulsive_tau (flow step size)",
                                           visible=track_mode_visible["repulsive"])
                        rep_settle_iters = gr.Slider(5, 200, value=defaults["repulsive_settle_iters"], step=5,
                                                     label="repulsive_settle_iters (>= 1)",
                                                     visible=track_mode_visible["repulsive"])
                        rep_resample_every = gr.Slider(5, 100, value=defaults["repulsive_resample_every"], step=1,
                                                       label="repulsive_resample_every",
                                                       visible=track_mode_visible["repulsive"])
                        rep_stall_window = gr.Slider(2, 64, value=defaults["repulsive_stall_window"], step=1,
                                                     label="repulsive_stall_window",
                                                     visible=track_mode_visible["repulsive"])
                        rep_stall_tol = gr.Slider(0.005, 0.20, value=defaults["repulsive_stall_area_tol"], step=0.005,
                                                  label="repulsive_stall_area_tol",
                                                  visible=track_mode_visible["repulsive"])
                        # Plugin generators: one schema-driven section each.
                        track_plugin_outputs = _plugin_components(gr, track_sections,
                                                                  generator_default)
                        track_plugin_controls = _plugin_controls(track_plugin_outputs,
                                                                 track_sections)
                        gr.Markdown("### Resolution (constant-spacing)")
                        spacing = gr.Slider(0.1, 1.0, value=defaults["spacing"], step=0.02, label="spacing (m)")
                        n_max = gr.Slider(128, 512, value=defaults["n_max"], step=8, label="N_max")
                        gr.Markdown("### Relaxation")
                        relax_iters = gr.Slider(0, 600, value=defaults["relax_iters"], step=10, label="relax_iters")
                        sep = gr.Slider(0.0, 2.0, value=defaults["relax_sep_relax"], step=0.1, label="sep factor")
                        spc = gr.Slider(0.0, 2.0, value=defaults["relax_spc_relax"], step=0.1, label="spc factor")
                        bend = gr.Slider(0.0, 2.0, value=defaults["relax_bend_relax"], step=0.1, label="bend factor")
                        margin = gr.Slider(0.0, 0.5, value=defaults["relax_margin"], step=0.01, label="relax_margin")
                        gr.Markdown("### PBD separation (broadphase / narrowphase)")
                        sep_every = gr.Slider(1, 150, value=defaults["relax_sep_every"], step=1,
                                              label="K — broadphase refresh interval (sweeps)")
                        sep_slots = gr.Slider(0, 64, value=defaults["relax_sep_cache_slots"], step=1,
                                              label="cache slots — broadphase candidates/bead (0 = exact dense)")
                        sep_skin = gr.Slider(0.0, 2.0, value=defaults["relax_sep_cache_skin"], step=0.1,
                                             label="cache skin — broadphase margin (× target)")
                        gr.Markdown("### Batch")
                        grid_n = gr.Dropdown([3, 4, 5, 6], value=defaults["grid_n"], label="grid (n x n)")
                        seed = gr.Number(value=defaults["seed"], precision=0, label="seed")
                        batch_size = gr.Dropdown([256, 1024, 2048, 4096, 8192], value=defaults["batch_size"], label="batch size")
                        with gr.Row():
                            reroll = gr.Button("reroll seed")
                            generate = gr.Button("Generate", variant="primary")
                        auto = gr.Checkbox(value=True, label="auto-update")
                    with gr.Column(scale=2):
                        stats = gr.Markdown("")
                        with gr.Row():
                            prev_btn = gr.Button("◀ prev")
                            page_lbl = gr.Markdown("page 1/1")
                            next_btn = gr.Button("next ▶")
                        plot = gr.Plot()

                # State: cached Track object and current page index
                track_state = gr.State(None)
                page_state = gr.State(0)

                controls = [generator, half_width, scale, min_np, max_np, min_dist, samples_per_seg,
                            hull_disp, rad, edgy, handle_clamp, polar_knots, polar_radial,
                            polar_angular, vor_sites, vor_layout, vor_control, vor_radial, vor_angular,
                            checkpoint_count, checkpoint_radius_min_frac, checkpoint_angle_jitter,
                            checkpoint_turn_rate, checkpoint_steer_gain, checkpoint_lookahead_frac,
                            checkpoint_best_of_k, checkpoint_clip_fallback,
                            rep_grow_min, rep_grow_max, rep_domain_frac, rep_domain_init_ratio,
                            rep_obs_count_min, rep_obs_count_max, rep_obs_rad_min, rep_obs_rad_max,
                            rep_ratchet, rep_alpha, rep_beta, rep_tau,
                            rep_settle_iters, rep_resample_every, rep_stall_window, rep_stall_tol,
                            spacing, n_max, relax_iters, sep, spc, bend, margin,
                            sep_every, sep_slots, sep_skin, grid_n, seed, batch_size]
                if len(controls) != len(TRACK_CONTROL_KEYS):
                    raise RuntimeError("track control list and key list are out of sync")
                controls = controls + track_plugin_controls

                track_mode_outputs = [
                    sampling_md, min_np, max_np, min_dist,
                    smoothing_md, samples_per_seg,
                    bezier_md, rad, edgy, handle_clamp,
                    hull_md, hull_disp,
                    polar_md, polar_knots, polar_radial, polar_angular,
                    vor_md, vor_sites, vor_layout, vor_control, vor_radial, vor_angular,
                    checkpoint_md, checkpoint_count, checkpoint_radius_min_frac,
                    checkpoint_angle_jitter, checkpoint_turn_rate, checkpoint_steer_gain,
                    checkpoint_lookahead_frac, checkpoint_best_of_k, checkpoint_clip_fallback,
                    repulsive_md, rep_grow_min, rep_grow_max, rep_domain_frac, rep_domain_init_ratio,
                    rep_obs_count_min, rep_obs_count_max, rep_obs_rad_min, rep_obs_rad_max,
                    rep_ratchet, rep_alpha, rep_beta, rep_tau,
                    rep_settle_iters, rep_resample_every, rep_stall_window, rep_stall_tol,
                ]

                if len(track_mode_outputs) != len(track_mode_visibility(generator_default)):
                    raise RuntimeError(
                        "track_mode_outputs is out of sync with TRACK_MODE_SECTION_SIZES"
                    )

                def _track_mode_update(generator_name):
                    flags = (track_mode_visibility(generator_name)
                             + plugin_section_visibility(generator_name, track_sections))
                    return [gr.update(visible=flag) for flag in flags]

                generator.change(_track_mode_update, [generator],
                                 track_mode_outputs + track_plugin_outputs)

                @_gpu_serialized
                def _generate(*vals):
                    try:   # _collect too: a bad plugin textbox shows the error figure
                        p = _collect(*vals, plugin_keys=track_plugin_keys)
                        gn = int(p["grid_n"])
                        track = generate_batch(p)
                        fig = render_page(track, 0, gn)
                        st = _stats(track)
                        lbl = f"page 1/{n_pages(_track_num_envs(track), gn)}"
                        return fig, _stats_md(st), track, 0, lbl
                    except Exception as exc:  # keep the UI alive; full traceback is logged
                        msg = _ui_error_message(exc, "track render")
                        err_fig = plt.figure(figsize=(5, 3))
                        err_fig.text(0.5, 0.5, f"error: {msg}", ha="center", va="center",
                                     fontsize=9, color="red", wrap=True)
                        err_st = {"error": msg, "yield": 0.0, "n_valid": 0,
                                  "mean_len": float("nan"), "mean_thickness": float("nan"), "count": 0}
                        return err_fig, _stats_md(err_st), None, 0, "page 1/1"

                @_gpu_serialized
                def _go(track, page, gn, delta):
                    if track is None:
                        return gr.update(), page, gr.update()
                    np_ = n_pages(_track_num_envs(track), int(gn))
                    new = max(0, min(int(page) + delta, np_ - 1))
                    fig = render_page(track, new, int(gn))
                    return fig, new, f"page {new + 1}/{np_}"

                generate.click(_generate, controls, [plot, stats, track_state, page_state, page_lbl])
                reroll.click(lambda s: int(s) + 1, seed, seed).then(
                    _generate, controls, [plot, stats, track_state, page_state, page_lbl])

                prev_btn.click(lambda t, pg, g: _go(t, pg, g, -1),
                               [track_state, page_state, grid_n], [plot, page_state, page_lbl])
                next_btn.click(lambda t, pg, g: _go(t, pg, g, +1),
                               [track_state, page_state, grid_n], [plot, page_state, page_lbl])

                def _maybe(*vals):
                    *rest, auto_on = vals
                    if not auto_on:
                        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
                    return _generate(*rest)
                for c in controls:
                    ev = _auto_update_event(gr, c)
                    ev(_maybe, controls + [auto], [plot, stats, track_state, page_state, page_lbl])

                app.load(_generate, controls, [plot, stats, track_state, page_state, page_lbl])
            with gr.Tab("Gates"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Gate generator")
                        gate_available_generators = registry.available("gate_generator")
                        gate_generator_default = gate_defaults["gate_generator"] if gate_defaults["gate_generator"] in gate_available_generators else "bezier"
                        gate_mode_visible = gate_visible_sections(gate_generator_default)
                        gate_ordering_choices = gate_supported_orderings(gate_generator_default)
                        gate_ordering_default = gate_defaults["gate_ordering"]
                        if gate_ordering_default not in gate_ordering_choices:
                            gate_ordering_default = gate_default_ordering(gate_generator_default)
                        gate_generator = gr.Dropdown(gate_available_generators, value=gate_generator_default,
                                                     label="generator method")
                        gate_ordering = gr.Dropdown(gate_ordering_choices,
                                                    value=gate_ordering_default, label="ordering")
                        gr.Markdown("### Gate layout")
                        gate_width = gr.Slider(0.0, 1.0, value=gate_defaults["gate_width"], step=0.01,
                                               label="gate_width [world units]")
                        gate_scale = gr.Slider(0.25, 20.0, value=gate_defaults["gate_scale"], step=0.25,
                                               label="scale [x]")
                        gr.Markdown("### Gate Collisions")
                        gr.Markdown("Center spacing target = 2 * gate_radius.")
                        gate_radius = gr.Slider(0.0, 10.0, value=gate_defaults["gate_radius"], step=0.005,
                                                label="gate_radius [world units]")
                        gate_solve_iters = gr.Slider(0, 64, value=gate_defaults["gate_solve_iters"], step=1,
                                                     label="gate_solve_iters")
                        gate_show_raw = gr.Checkbox(value=gate_defaults["gate_show_raw"],
                                                    label="show raw anchors (skip collisions)")
                        gate_point_md = gr.Markdown("### Sampling (point-family)", visible=gate_mode_visible["point"])
                        gate_point_note = gr.Markdown("For Bezier/Hull gates, sampled anchors become gate centers.",
                                                      visible=gate_mode_visible["point"])
                        gate_min_np = gr.Slider(2, 32, value=gate_defaults["gate_min_num_points"], step=1,
                                                label="min sampled anchors", visible=gate_mode_visible["point"])
                        gate_max_np = gr.Slider(2, 32, value=gate_defaults["gate_max_num_points"], step=1,
                                                label="max sampled anchors", visible=gate_mode_visible["point"])
                        gate_min_point_distance = gr.Slider(0.01, 0.30, value=gate_defaults["gate_min_point_distance"],
                                                            step=0.005, label="min_point_distance [pre-scale world units]",
                                                            visible=gate_mode_visible["point"])
                        gate_polar_md = gr.Markdown("### Polar controls", visible=gate_mode_visible["polar"])
                        gate_polar_knots = gr.Slider(4, 32, value=gate_defaults["gate_polar_num_knots"], step=1,
                                                     label="polar knots", visible=gate_mode_visible["polar"])
                        gate_polar_radial = gr.Slider(0.0, 0.85, value=gate_defaults["gate_polar_radial_jitter"],
                                                      step=0.01, label="polar radial jitter",
                                                      visible=gate_mode_visible["polar"])
                        gate_polar_angular = gr.Slider(0.0, 0.45, value=gate_defaults["gate_polar_angular_jitter"],
                                                       step=0.01, label="polar angular jitter",
                                                       visible=gate_mode_visible["polar"])
                        gate_vor_md = gr.Markdown("### Voronoi controls", visible=gate_mode_visible["voronoi"])
                        gate_vor_sites = gr.Slider(32, 512, value=gate_defaults["gate_voronoi_num_sites"], step=16,
                                                   label="voronoi sites", visible=gate_mode_visible["voronoi"])
                        gate_vor_layout = gr.Dropdown(["void_ring", "ring", "clustered", "mixed"],
                                                      value=gate_defaults["gate_voronoi_site_layout"],
                                                      label="voronoi site layout",
                                                      visible=gate_mode_visible["voronoi"])
                        gate_vor_control = gr.Slider(3, 40, value=gate_defaults["gate_voronoi_control_points"],
                                                     step=1, label="voronoi control points",
                                                     visible=gate_mode_visible["voronoi"])
                        gate_vor_radial = gr.Slider(0.0, 0.85, value=gate_defaults["gate_voronoi_radial_variation"],
                                                    step=0.01, label="voronoi radial variation",
                                                    visible=gate_mode_visible["voronoi"])
                        gate_vor_angular = gr.Slider(0.0, 0.25, value=gate_defaults["gate_voronoi_angular_jitter"],
                                                     step=0.01, label="voronoi angular jitter",
                                                     visible=gate_mode_visible["voronoi"])
                        gate_checkpoint_md = gr.Markdown("### Checkpoint controls", visible=gate_mode_visible["checkpoint"])
                        gate_checkpoint_count = gr.Slider(3, 32, value=gate_defaults["gate_checkpoint_count"],
                                                          step=1, label="checkpoint_count",
                                                          visible=gate_mode_visible["checkpoint"])
                        gate_checkpoint_radius_min_frac = gr.Slider(0.1, 0.9,
                                                                    value=gate_defaults["gate_checkpoint_radius_min_frac"],
                                                                    step=0.01, label="checkpoint_radius_min_frac",
                                                                    visible=gate_mode_visible["checkpoint"])
                        gate_checkpoint_angle_jitter = gr.Slider(0.0, 0.9,
                                                                 value=gate_defaults["gate_checkpoint_angle_jitter"],
                                                                 step=0.01, label="checkpoint_angle_jitter",
                                                                 visible=gate_mode_visible["checkpoint"])
                        # Plugin gate generators: one schema-driven section each.
                        gate_plugin_outputs = _plugin_components(gr, gate_sections,
                                                                 gate_generator_default)
                        gate_plugin_controls = _plugin_controls(gate_plugin_outputs,
                                                                gate_sections)
                        gr.Markdown("### Batch")
                        gate_grid_n = gr.Dropdown([3, 4, 5, 6], value=gate_defaults["gate_grid_n"],
                                                  label="grid (n x n)")
                        gate_seed = gr.Number(value=gate_defaults["gate_seed"], precision=0, label="seed")
                        gate_batch_size = gr.Dropdown([64, 256, 1024, 2048, 4096],
                                                      value=gate_defaults["gate_batch_size"], label="batch size")
                        with gr.Row():
                            gate_reroll = gr.Button("reroll seed")
                            gate_generate = gr.Button("Generate gates", variant="primary")
                        gate_auto = gr.Checkbox(value=True, label="auto-update")
                    with gr.Column(scale=2):
                        gate_stats = gr.Markdown("")
                        with gr.Row():
                            gate_prev_btn = gr.Button("◀ prev")
                            gate_page_lbl = gr.Markdown("page 1/1")
                            gate_next_btn = gr.Button("next ▶")
                        gate_plot = gr.Plot()

                gate_state = gr.State(None)
                gate_config_state = gr.State(None)
                gate_page_state = gr.State(0)
                gate_controls = [gate_generator, gate_ordering, gate_width, gate_radius, gate_solve_iters,
                                 gate_show_raw, gate_scale, gate_min_np, gate_max_np,
                                 gate_min_point_distance,
                                 gate_polar_knots, gate_polar_radial, gate_polar_angular,
                                 gate_vor_sites, gate_vor_layout, gate_vor_control,
                                 gate_vor_radial, gate_vor_angular,
                                 gate_checkpoint_count, gate_checkpoint_radius_min_frac,
                                 gate_checkpoint_angle_jitter, gate_grid_n, gate_seed, gate_batch_size]
                if len(gate_controls) != len(GATE_CONTROL_KEYS):
                    raise RuntimeError("gate control list and key list are out of sync")
                gate_controls = gate_controls + gate_plugin_controls

                gate_mode_outputs = [
                    gate_ordering,
                    gate_point_md, gate_point_note, gate_min_np, gate_max_np, gate_min_point_distance,
                    gate_polar_md, gate_polar_knots, gate_polar_radial, gate_polar_angular,
                    gate_vor_md, gate_vor_sites, gate_vor_layout, gate_vor_control,
                    gate_vor_radial, gate_vor_angular,
                    gate_checkpoint_md, gate_checkpoint_count, gate_checkpoint_radius_min_frac,
                    gate_checkpoint_angle_jitter,
                ]

                def _gate_mode_update(generator_name, current_ordering):
                    supported = gate_supported_orderings(generator_name)
                    ordering_value = current_ordering if current_ordering in supported \
                        else gate_default_ordering(generator_name)
                    visible = gate_visible_sections(generator_name)
                    return [
                        gr.update(choices=supported, value=ordering_value),
                        gr.update(visible=visible["point"]),
                        gr.update(visible=visible["point"]),
                        gr.update(visible=visible["point"]),
                        gr.update(visible=visible["point"]),
                        gr.update(visible=visible["point"]),
                        gr.update(visible=visible["polar"]),
                        gr.update(visible=visible["polar"]),
                        gr.update(visible=visible["polar"]),
                        gr.update(visible=visible["polar"]),
                        gr.update(visible=visible["voronoi"]),
                        gr.update(visible=visible["voronoi"]),
                        gr.update(visible=visible["voronoi"]),
                        gr.update(visible=visible["voronoi"]),
                        gr.update(visible=visible["voronoi"]),
                        gr.update(visible=visible["voronoi"]),
                        gr.update(visible=visible["checkpoint"]),
                        gr.update(visible=visible["checkpoint"]),
                        gr.update(visible=visible["checkpoint"]),
                        gr.update(visible=visible["checkpoint"]),
                    ] + [gr.update(visible=flag)
                         for flag in plugin_section_visibility(generator_name, gate_sections)]

                @_gpu_serialized
                def _generate_gates(*vals):
                    try:   # _collect_gate too: a bad plugin textbox shows the error figure
                        p = _collect_gate(*vals, plugin_keys=gate_plugin_keys)
                        gn = int(p["gate_grid_n"])
                        gates, cfg = generate_gate_batch(p)
                        fig = render_gate_page(gates, cfg, 0, gn)
                        st = _gate_stats(gates, cfg)
                        lbl = f"page 1/{n_pages(_gate_num_envs(gates), gn)}"
                        return fig, _gate_stats_md(st), gates, cfg, 0, lbl
                    except Exception as exc:  # keep the UI alive; full traceback is logged
                        msg = _ui_error_message(exc, "gate render")
                        err_fig = plt.figure(figsize=(5, 3))
                        err_fig.text(0.5, 0.5, f"error: {msg}", ha="center", va="center",
                                     fontsize=9, color="red", wrap=True)
                        err_st = {"error": msg, "yield": 0.0, "n_valid": 0,
                                  "n_invalid": 0, "mean_count": 0.0,
                                  "min_center_distance": float("nan"),
                                  "target_center_distance": float("nan")}
                        return err_fig, _gate_stats_md(err_st), None, None, 0, "page 1/1"

                @_gpu_serialized
                def _go_gates(gates, cfg, page, gn, delta):
                    if gates is None or cfg is None:
                        return gr.update(), page, gr.update()
                    np_ = n_pages(_gate_num_envs(gates), int(gn))
                    new = max(0, min(int(page) + delta, np_ - 1))
                    fig = render_gate_page(gates, cfg, new, int(gn))
                    return fig, new, f"page {new + 1}/{np_}"

                gate_generator.change(_gate_mode_update, [gate_generator, gate_ordering],
                                      gate_mode_outputs + gate_plugin_outputs)
                gate_generate.click(_generate_gates, gate_controls,
                                    [gate_plot, gate_stats, gate_state, gate_config_state,
                                     gate_page_state, gate_page_lbl])
                gate_reroll.click(lambda s: int(s) + 1, gate_seed, gate_seed).then(
                    _generate_gates, gate_controls,
                    [gate_plot, gate_stats, gate_state, gate_config_state, gate_page_state, gate_page_lbl])
                gate_prev_btn.click(lambda g, cfg, pg, gn: _go_gates(g, cfg, pg, gn, -1),
                                    [gate_state, gate_config_state, gate_page_state, gate_grid_n],
                                    [gate_plot, gate_page_state, gate_page_lbl])
                gate_next_btn.click(lambda g, cfg, pg, gn: _go_gates(g, cfg, pg, gn, +1),
                                    [gate_state, gate_config_state, gate_page_state, gate_grid_n],
                                    [gate_plot, gate_page_state, gate_page_lbl])

                def _maybe_gates(*vals):
                    *rest, auto_on = vals
                    if not auto_on:
                        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
                    return _generate_gates(*rest)
                for c in gate_controls:
                    ev = _auto_update_event(gr, c)
                    ev(_maybe_gates, gate_controls + [gate_auto],
                       [gate_plot, gate_stats, gate_state, gate_config_state, gate_page_state, gate_page_lbl])

                app.load(_generate_gates, gate_controls,
                         [gate_plot, gate_stats, gate_state, gate_config_state, gate_page_state, gate_page_lbl])

    return app


def main():
    build_app().launch()


if __name__ == "__main__":
    main()
