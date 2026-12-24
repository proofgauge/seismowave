"""seismowave - 2D elastic seismic wave (P & S) propagation and fault-rupture simulator."""

from seismowave.physics import (
    ElasticSolver,
    SimConfig,
    SimResult,
    Source,
    cfl_limit,
    ricker,
    run_simulation,
)
from seismowave.presets import (
    PRESET_ORDER,
    PRESETS,
    PresetSpec,
    build_model,
    get_preset,
    list_presets,
)

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PRESET_ORDER",
    "ElasticSolver",
    "PresetSpec",
    "SimConfig",
    "SimResult",
    "Source",
    "__version__",
    "build_model",
    "cfl_limit",
    "get_preset",
    "list_presets",
    "ricker",
    "run_simulation",
]
