"""Collision validation, model compatibility, and fast ML prediction endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from impacttrace.collision.engine import build_collision_configuration
from impacttrace.normalization.normalizer import normalize_prediction_result
from impacttrace.prediction.engine import prediction_engine
from impacttrace.profiles.service import profile_service
from impacttrace.schemas.collision import CollisionInputRequest
from impacttrace.schemas.common import ErrorCode, ImpactTraceError
from impacttrace.visualization.engine import build_collision_visualization

router = APIRouter(tags=["predictions"])


def _resolve_two_profiles(req: CollisionInputRequest):
    """Resolve inline or UUID-referenced target and impactor `BodyProfile` objects for collision validation and prediction.

    Args:
        req: `CollisionInputRequest`.

    Returns:
        Tuple `(target_profile, impactor_profile)`.

    Raises:
        ImpactTraceError: If either body profile cannot be resolved.
    """
    target = req.target_profile or (
        profile_service.get_profile(req.target_profile_id) if req.target_profile_id else None
    )
    impactor = req.impactor_profile or (
        profile_service.get_profile(req.impactor_profile_id) if req.impactor_profile_id else None
    )
    if target is None or impactor is None:
        raise ImpactTraceError(
            ErrorCode.INVALID_INPUT,
            "Both target and impactor profiles must be provided (by ID or inline BodyProfile).",
            field_paths=["target_profile_id", "impactor_profile_id"],
        )
    return target, impactor


@router.get("/models")
def list_models():
    """List models."""
    return {
        "models": prediction_engine.list_models(),
        "datasets": prediction_engine.list_datasets(),
    }


@router.post("/collisions/validate")
def validate_collision(req: CollisionInputRequest):
    """POST `/api/v1/collisions/validate`: compute derived collision kinematics and evaluate compatibility across all registered ML models."""
    target, impactor = _resolve_two_profiles(req)
    cfg = build_collision_configuration(req, target=target, impactor=impactor)
    compat_all = prediction_engine.check_all_compatibility(cfg)
    return {"configuration": cfg, "compatibility": compat_all}


@router.post("/predictions")
def run_prediction(req: CollisionInputRequest):
    """POST `/api/v1/predictions`: execute auto-routed ML/analytic collision prediction and return normalized outcomes plus a clearly labeled ML schematic."""
    target, impactor = _resolve_two_profiles(req)
    cfg = build_collision_configuration(req, target=target, impactor=impactor)
    compat_all = prediction_engine.check_all_compatibility(cfg)
    raw = prediction_engine.predict(cfg, preferred_model_id=req.preferred_model_id)
    result = normalize_prediction_result(cfg, raw)
    viz = build_collision_visualization(cfg, result)
    return {
        "configuration": cfg,
        "result": result,
        "visualization": viz,
        "all_model_compatibility": compat_all,
    }
