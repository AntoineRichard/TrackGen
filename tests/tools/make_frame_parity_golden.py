"""Freeze the 0.3 ``FrameChecker`` hits as a parity golden for ``GateSDFChecker``.

A CPU ``GateGenerator`` (E=16, ``gate_width=0.9``, seed 11, ``z_profile="random_walk"``,
plus ``GEN_EXTRA``: ``scale=10``, ``z_max=3``, ``z_max_step=0.5``,
``gate_align="full_tangent"``) makes the gates. For each of ``SWEEPS`` ``next_cp``
settings (the first all zeros, so the window's ``prev`` index wraps to the last gate; the
others uniform in ``[0, count)``), 64 positions per env are sampled in the target gate's local frame and posed to world:
``y, z`` uniform in ``[-1.2, 1.2]`` and ``x`` uniform in ``[-0.15, 0.15]`` (inside the
+/-1.2 m box, but concentrated near the 5 cm thick frame so that a useful share of the
samples hit). ``FrameChecker(seq, E, radius=0.05, frame_thickness=0.3,
frame_depth=0.05)`` is queried on each (sweep, sample) and its ``hit`` is saved together
with the gate arrays, positions and ``next_cp`` to ``tests/goldens/frame_parity_0.3.npz``.

No sample is excluded: the 0.3 hits are compared exactly against the new checker.

This is a 0.3 tool: 0.4 removed ``FrameChecker`` and the flat ``GateGenConfig``, so it
only runs on a v0.3.0 checkout. Copy this file into one
(``git worktree add /tmp/tg-0.3 v0.3.0``) and run it there with
``python -m tests.tools.make_frame_parity_golden``, then copy the ``.npz`` back. The 0.3
imports live inside the functions (``FrameChecker`` through ``importlib``, since its 0.3
module path no longer exists), so importing this module and collecting tests on 0.4
never needs them.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import warp as wp

GOLDEN = Path(__file__).resolve().parents[1] / "goldens" / "frame_parity_0.3.npz"

DEV = "cpu"
E = 16
SAMPLES = 64
SWEEPS = 4
SEED = 11
GATE_WIDTH = 0.9
RADIUS = 0.05
FRAME_THICKNESS = 0.3
FRAME_DEPTH = 0.05
#: Beyond the brief's values: at the default ``scale=1`` a 0.9 m gate fails the
#: ``crossing`` check in every env, and ``z_max=0`` keeps ``random_walk`` flat; these
#: give 16 valid envs with real heights and full 3-D (pitched) gate orientations.
GEN_EXTRA = dict(scale=10.0, z_max=3.0, z_max_step=0.5, gate_align="full_tangent")

#: Every array field of ``GateSequence`` (saved with a ``gate_`` prefix).
GATE_FIELDS = ("position", "tangent", "forward", "orientation", "half_size", "left",
               "right", "valid", "count", "generation", "fail_mask")


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v [..., 3]`` by the Warp-convention (x, y, z, w) quaternions ``q``."""
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _generate():
    from track_gen import GateGenConfig, GateGenerator, PerEnvSeededRNG

    cfg = GateGenConfig(device=DEV, num_envs=E, gate_width=GATE_WIDTH,
                        z_profile="random_walk", **GEN_EXTRA)
    return GateGenerator(cfg, PerEnvSeededRNG(seeds=SEED, num_envs=E, device=DEV)
                         ).generate().clone()


def _sample(gates: dict, rng: np.random.Generator):
    """``(next_cp [S, E], positions [S, SAMPLES, E, 3])`` around each target gate."""
    G = gates["position"].shape[0] // E
    n = np.minimum(gates["count"], G)
    pos = gates["position"].reshape(E, G, 3).astype(np.float64)
    quat = gates["orientation"].reshape(E, G, 4).astype(np.float64)
    next_cp = np.zeros((SWEEPS, E), np.int32)
    out = np.zeros((SWEEPS, SAMPLES, E, 3), np.float64)
    for s in range(SWEEPS):
        for e in range(E):
            if s > 0 and n[e] > 0:
                next_cp[s, e] = rng.integers(0, n[e])
            t = next_cp[s, e] % n[e] if n[e] > 0 else 0
            c, q = pos[e, t], quat[e, t]
            if not (np.isfinite(c).all() and np.isfinite(q).all()):
                c, q = np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
            local = np.stack([rng.uniform(-0.15, 0.15, SAMPLES),
                              rng.uniform(-1.2, 1.2, SAMPLES),
                              rng.uniform(-1.2, 1.2, SAMPLES)], axis=-1)
            out[s, :, e] = c + quat_rotate(np.broadcast_to(q, (SAMPLES, 4)), local)
    return next_cp, out.astype(np.float32)


def main() -> None:
    FrameChecker = importlib.import_module("track_gen._src.collision_frames").FrameChecker

    wp.init()
    seq = _generate()
    gates = {f: getattr(seq, f).numpy() for f in GATE_FIELDS}
    next_cp, positions = _sample(gates, np.random.default_rng(SEED))

    chk = FrameChecker(seq, E, radius=RADIUS, frame_thickness=FRAME_THICKNESS,
                       frame_depth=FRAME_DEPTH)
    pos_buf = wp.zeros(E, dtype=wp.vec3f, device=DEV)
    next_buf = wp.zeros(E, dtype=wp.int32, device=DEV)
    chk.bind_inputs(pos_buf)
    chk.bind_window(next_buf)
    hit = np.zeros((SWEEPS, SAMPLES, E), np.int32)
    for s in range(SWEEPS):
        next_buf.assign(next_cp[s])
        for k in range(SAMPLES):
            pos_buf.assign(positions[s, k])
            hit[s, k] = chk.query().hit.numpy()

    frac = float(hit.mean())
    assert frac >= 0.10, f"only {frac:.1%} of the samples hit; the golden is too weak"
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        GOLDEN, **{f"gate_{f}": v for f, v in gates.items()},
        num_envs=np.int32(E), max_gates=np.int32(seq.layout.stride),
        radius=np.float32(RADIUS), frame_thickness=np.float32(FRAME_THICKNESS),
        frame_depth=np.float32(FRAME_DEPTH), next_cp=next_cp, positions=positions,
        hit=hit)
    print(f"wrote {GOLDEN} ({hit.size} samples, {frac:.1%} hits, "
          f"valid envs {int(gates['valid'].sum())}/{E})")


if __name__ == "__main__":
    main()
