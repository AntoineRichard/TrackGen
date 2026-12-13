"""track_gen — GPU-batched race-track generator.

The public API is the Warp pipeline plus its result types. The heavy Warp
implementation lives in the layered internal subpackages; this module
re-exports the supported surface. NVIDIA Warp (``warp-lang``) is a required core
dependency — this is a Warp-first library, so the surface is imported eagerly.
``track_gen.presets`` is loaded lazily on first attribute access so ``import track_gen``
stays free of ``track_gen.pipeline`` and ``track_gen.plugin``.
"""
from __future__ import annotations

import importlib

from ._version import __version__
from ._types import Layout
from .results import GateSequence, Track
from ._facades.track_generator import TrackGenerator
from ._facades.gate_generator import GateGenerator
from ._kernels.rng_utils import PerEnvSeededRNG
from . import collision
from . import props
from . import checkpoints
from . import progress
from . import localize
from . import course
from . import heightfield
from . import results
from . import tools
from .results import (HasBand, HasCenterline, HasCheckpoints, HasGateFrames, HasGates,
                      HasGeneration, HasValidity)

__all__ = [
    "TrackGenerator",
    "Track",
    "GateGenerator",
    "GateSequence",
    "Layout",
    "presets",
    "HasBand",
    "HasCenterline",
    "HasCheckpoints",
    "HasGateFrames",
    "HasGates",
    "HasGeneration",
    "HasValidity",
    "results",
    "tools",
    "PerEnvSeededRNG",
    "collision",
    "props",
    "checkpoints",
    "progress",
    "localize",
    "course",
    "heightfield",
    "__version__",
]


def __getattr__(name: str):
    if name == "presets":
        mod = importlib.import_module(".pipeline.presets", __name__)
        globals()["presets"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
