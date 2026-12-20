"""Edge & Sparse-MoE On-Device AI Memory, Decode Speed & Unit-Economics Sizer."""

from .catalog import (
    HARDWARE_CATALOG,
    MODEL_CATALOG,
    QUANTIZATION_PRESETS,
    HardwareProfile,
    ModelSpec,
    QuantizationSpec,
    get_hardware,
    get_model,
    get_quantization,
    list_hardware,
    list_models,
)
from .estimator import (
    EconomicsResult,
    MemoryBudgets,
    SizingResult,
    StepUpComparison,
    compare_hardware_step_up,
    estimate_economics,
    estimate_sizing,
    make_custom_model,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "HARDWARE_CATALOG",
    "MODEL_CATALOG",
    "QUANTIZATION_PRESETS",
    "HardwareProfile",
    "ModelSpec",
    "QuantizationSpec",
    "MemoryBudgets",
    "SizingResult",
    "EconomicsResult",
    "StepUpComparison",
    "get_hardware",
    "get_model",
    "get_quantization",
    "list_hardware",
    "list_models",
    "make_custom_model",
    "estimate_sizing",
    "estimate_economics",
    "compare_hardware_step_up",
]
