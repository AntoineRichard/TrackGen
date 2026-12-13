"""track_gen — GPU-batched race-track generator.

The public API is the Warp pipeline plus its result types. The heavy Warp
implementation lives in the layered internal subpackages; this module
re-exports the supported surface. NVIDIA Warp (``warp-lang``) is a required core
dependency — this is a Warp-first library, so the surface is imported eagerly.
"""

from ._version import __version__
from ._types import GateGenConfig, Layout, TrackGenConfig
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
    "TrackGenConfig",
    "Track",
    "GateGenerator",
    "GateGenConfig",
    "GateSequence",
    "Layout",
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
