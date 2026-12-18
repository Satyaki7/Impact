"""Component 4: Collision Prediction Engine."""

from impacttrace.prediction.compatibility import (
    evaluate_compatibility,
    select_best_compatible_model,
)
from impacttrace.prediction.engine import CollisionPredictionEngine, prediction_engine
from impacttrace.prediction.registry import DATASET_REGISTRY, MODEL_REGISTRY

__all__ = [
    "CollisionPredictionEngine",
    "DATASET_REGISTRY",
    "MODEL_REGISTRY",
    "evaluate_compatibility",
    "prediction_engine",
    "select_best_compatible_model",
]
