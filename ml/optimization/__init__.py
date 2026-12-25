"""Rule-constrained nutrient optimization and feedback recording."""

from ml.optimization.feedback import append_feedback_to_client_buffer, compute_prediction_error
from ml.optimization.optimizer import (
    CROP_TARGET_DEFAULTS,
    CropTargetRanges,
    NutrientOptimizer,
    OptimizationResult,
    RecommendationItem,
)

__all__ = [
    "CROP_TARGET_DEFAULTS",
    "CropTargetRanges",
    "NutrientOptimizer",
    "OptimizationResult",
    "RecommendationItem",
    "append_feedback_to_client_buffer",
    "compute_prediction_error",
]
