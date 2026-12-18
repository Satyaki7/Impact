"""Persisted experiment records and side-by-side comparison endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter

from impacttrace.experiments.service import experiment_service
from impacttrace.schemas.common import ErrorCode, ImpactTraceError
from impacttrace.schemas.experiment import (
    ExperimentComparisonRequest,
    ExperimentCreateRequest,
)

router = APIRouter(tags=["experiments"])


@router.post("/experiments")
def create_experiment(req: ExperimentCreateRequest):
    """POST `/api/v1/experiments`: execute a fast ML collision prediction and persist it as an immutable experiment record."""
    return experiment_service.create_and_run_experiment(req)


@router.get("/experiments")
def list_experiments(limit: int = 50):
    """GET `/api/v1/experiments`: list persisted experiment records ordered newest-first."""
    return experiment_service.list_experiments(limit=limit)


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: UUID):
    """GET `/api/v1/experiments/{experiment_id}`: retrieve one saved experiment record by UUID."""
    rec = experiment_service.get_experiment(experiment_id)
    if rec is None:
        raise ImpactTraceError(ErrorCode.ARTIFACT_MISSING, f"Experiment {experiment_id} not found.", http_status=404)
    return rec


@router.post("/experiments/compare")
def compare_experiments(req: ExperimentComparisonRequest):
    """POST `/api/v1/experiments/compare`: align metrics and highlight method differences across selected experiments."""
    return experiment_service.compare_experiments(req.experiment_ids)
