"""Schemas for Component 10: Experiment Management System."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from impacttrace.schemas.collision import CollisionConfiguration, CollisionInputRequest
from impacttrace.schemas.common import SCHEMA_VERSION
from impacttrace.schemas.result import NormalizedImpactResult


class ExperimentCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    collision_input: CollisionInputRequest
    parent_experiment_id: UUID | None = None
    notes: str = ""


class ExperimentRecord(BaseModel):
    schema_version: str = SCHEMA_VERSION
    experiment_id: UUID = Field(default_factory=uuid4)
    workspace_id: str = "local-default"
    owner_id: str | None = None
    title: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    parent_experiment_id: UUID | None = None
    config_hash: str
    configuration: CollisionConfiguration
    result: NormalizedImpactResult | None = None
    notes: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ExperimentComparisonRequest(BaseModel):
    experiment_ids: list[UUID] = Field(min_length=2, max_length=10)


class ExperimentComparisonResponse(BaseModel):
    experiments: list[ExperimentRecord]
    aligned_metrics: list[dict[str, Any]]
    method_differences: list[str]
    limitations: list[str]


class PresetExperiment(BaseModel):
    preset_id: str
    number: int
    title: str
    category: str
    description: str
    scientific_disclaimer: str
    target_template_id: str
    impactor_template_id: str
    speed_v_esc: float
    impact_angle_deg: float
    recommended_model_id: str | None = None
    parameters_to_explore: list[str] = Field(default_factory=list)
