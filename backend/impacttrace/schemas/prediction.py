"""Schemas for Component 4: Collision Prediction Engine & Compatibility Layer."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from impacttrace.schemas.common import ApplicabilityStatus, MethodLabel


class FeatureRange(BaseModel):
    min_val: float
    max_val: float
    unit: str
    strict_min: bool = False
    strict_max: bool = False


class DatasetCard(BaseModel):
    dataset_id: str
    name: str
    citation: str
    row_count: int
    simulation_code: str
    eos: str
    materials: list[str]
    resolution_note: str
    initial_structure_note: str
    units: str
    source_path: str
    compatible_with: list[str] = Field(default_factory=list)
    notes: str = ""


class ModelCard(BaseModel):
    model_id: str
    name: str
    version: str
    method: MethodLabel
    dataset_id: str
    citation: str
    required_features: list[str]
    feature_ranges: dict[str, FeatureRange]
    supported_physics: dict[str, Any]
    unsupported_physics: list[str]
    outputs_provided: list[str]
    unavailable_outputs: list[str]
    calibration_metrics: dict[str, Any] = Field(default_factory=dict)
    artifact_sha256: str | None = None
    is_available: bool = True
    availability_note: str = ""


class TransformationStep(BaseModel):
    step: str
    input_name: str
    output_name: str
    equation_or_rule: str
    value: float | str


class CompatibilityReport(BaseModel):
    model_id: str
    status: ApplicabilityStatus
    mapped_features: dict[str, float] = Field(default_factory=dict)
    feature_order: list[str] = Field(default_factory=list)
    transformations: list[TransformationStep] = Field(default_factory=list)
    range_checks: dict[str, str] = Field(default_factory=dict)
    unrepresented_properties: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    recommended_alternatives: list[str] = Field(default_factory=list)


class RawModelPrediction(BaseModel):
    model_id: str
    model_version: str
    method: MethodLabel
    collision_regime: str
    raw_class_id: int | None = None
    class_probabilities: dict[str, float] | None = None
    largest_remnant_mass_earth: float | None = None
    largest_remnant_mass_ratio: float | None = None
    largest_remnant_iron_fraction: float | None = None
    largest_remnant_water_fraction: float | None = None
    second_remnant_mass_earth: float | None = None
    second_remnant_mass_ratio: float | None = None
    second_remnant_iron_fraction: float | None = None
    second_remnant_water_fraction: float | None = None
    debris_mass_earth: float | None = None
    prediction_intervals: dict[str, tuple[float, float]] = Field(default_factory=dict)
    uncertainty_note: str = ""
    compatibility: CompatibilityReport
    raw_extra: dict[str, Any] = Field(default_factory=dict)
