"""Private knobs for torch oracle experiments, outside the runtime API."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OracleConfig:
    """Standalone configuration dataclass for the PyTorch reference oracle."""

    # --- Generator selection + batching ---
    generator: str = "bezier"
    device: str = "cpu"
    num_envs: int = 1

    # --- Bezier / Hull params ---
    min_num_points: int = 9
    max_num_points: int = 13
    num_points_per_segment: int = 30
    min_point_distance: float = 0.05
    rad: float = 0.4
    edgy: float = 0.0
    scale: float = 1.0
    handle_clamp_frac: float = 0.4
    hull_displacement: float = 0.15

    # --- Checkpoint params ---
    checkpoint_count: int = 12
    checkpoint_radius_min_frac: float = 0.33
    checkpoint_angle_jitter: float = 0.55
    checkpoint_turn_rate: float = 0.42
    checkpoint_steer_gain: float = 0.65
    checkpoint_lookahead_frac: float = 0.16
    checkpoint_best_of_k: int = 4
    checkpoint_clip_fallback: bool = False

    # --- Polar params ---
    polar_num_knots: int = 12
    polar_radial_jitter: float = 0.60
    polar_angular_jitter: float = 0.30

    # --- Voronoi params ---
    voronoi_num_sites: int = 256
    voronoi_site_layout: str = "void_ring"
    voronoi_control_points: int = 18
    voronoi_radial_variation: float = 0.62
    voronoi_angular_jitter: float = 0.08

    # --- Repulsive params ---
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

    # --- Width / Relaxation / Output ---
    half_width: float = 0.1
    relax_enable: bool = True
    relax_solver: str = "xpbd"
    relax_tol: float = 0.02
    relax_band: int | None = None
    relax_iters: int = 50
    relax_accel: str = "chebyshev"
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

    num_points: int = 256
    spacing: float | None = None
    N_max: int = 384

    turning_tol: float = 0.1
    w_floor: float = 1e-3
    validity_border_check: bool = False

    # --- Z-profile ---
    z_profile: str = "flat"
    z_base: float = 0.0
    z_min: float = 0.0
    z_max: float = 0.0
    z_max_step: float = 0.0
    z_noise_amplitude: float = 0.0
    z_noise_harmonics: int = 3
    z_control_points: int = 10
    z_valid_grade: float = 0.0

    size: float = 1.0
    generator_params: Any = None
    on_invalid: str = "poison"

    # --- Torch oracle-specific knobs ---
    min_angle: float = (12.5 / 180) * math.pi
    num_harmonics: int = 5  # K
    decay_p: int = 2  # decay exponent: amplitude ~ amp / k**decay_p
    amplitude: float = 1.0
    num_centerline_samples: int = 256  # Fourier dense sample count (M_max)
    relax_chunk_size: int | None = None
    relax_use_warp: bool | None = None
    energy_steps: int = 800
    energy_lr: float = 3e-3
    energy_w_sep: float = 80.0
    energy_w_len: float = 8.0
    energy_w_bend: float = 1.0
    energy_w_anchor: float = 0.01
    tp_iters: int = 100
    tp_tau: float = 0.7
    tp_alpha: float = 2.0
    tp_beta: float = 4.5
    smooth_finish: bool = False
    smooth_finish_iters: int = 8
    smooth_finish_tau: float = 0.2
    max_regen_iters: int = 10

    @property
    def resolved_spacing(self) -> float:
        return float(0.6 * self.half_width) if self.spacing is None else float(self.spacing)
