"""Versioned FastAPI REST + SSE router aggregator (/api/v1/*)."""

from __future__ import annotations

from fastapi import APIRouter

from impacttrace.api.routers import atlas, bodies, experiments, health, jobs, predictions

router = APIRouter(prefix="/api/v1")
router.include_router(health.router)
router.include_router(bodies.router)
router.include_router(predictions.router)
router.include_router(jobs.router)
router.include_router(experiments.router)
router.include_router(atlas.router)
