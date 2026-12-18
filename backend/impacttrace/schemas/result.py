"""Schemas for Component 8: Result Normalisation Engine & Diagnostics."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from impacttrace.schemas.common import (
    ApplicabilityStatus,
    ArtifactRef,
    MethodLabel,
    Quantity,
    SCHEMA_VERSION,
)


class RemnantResult(BaseModel):
    remnant_id: str  # "LR", "SLR", "FRAG_3", ...
    label: str
    mass: Quantity
    estimated_radius: Quantity | None = None
    iron_mass_fraction: float | None = None
    silicate_mass_fraction: float | None = None
    water_mass_fraction: float | None = None
    position_m: list[float] | None = None
    velocity_m_s: list[float] | None = None
    particle_count: int | None = None
    target_origin_fraction: float | None = None
    impactor_origin_fraction: float | None = None
    mass_interval_earth: tuple[float, float] | None = None
    iron_interval: tuple[float, float] | None = None


class DebrisResult(BaseModel):
    total_mass: Quantity
    bound_mass: Quantity | None = None
    disk_mass: Quantity | None = None
    fallback_mass: Quantity | None = None
    roche_exterior_mass: Quantity | None = None
    unbound_escaping_mass: Quantity | None = None
    unresolved_mass: Quantity | None = None
    iron_mass_fraction: float | None = None
    water_mass_fraction: float | None = None
    target_origin_fraction: float | None = None
    impactor_origin_fraction: float | None = None
    disk_angular_momentum_kg_m2_s: float | None = None
    ida_canup_stewart_moon_mass_earth: float | None = None
    phase_fractions: dict[str, float] | None = None
    disk_candidate: bool = False
    disk_note: str | None = None


class DiagnosticEntry(BaseModel):
    quantity: str
    status: Literal["computed", "approximate", "unavailable", "invalid"]
    formula: str | None = None
    frame: str | None = None
    initial_value: float | None = None
    final_value: float | None = None
    residual: float | None = None
    relative_error: float | None = None
    unit: str | None = None
    note: str


class NormalizedImpactResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    result_id: UUID = Field(default_factory=uuid4)
    method: MethodLabel
    collision_regime: str
    class_probabilities: dict[str, float] | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    frame: str | None = "center_of_mass"
    analysis_time: Quantity | None = None
    remnants: list[RemnantResult] = Field(default_factory=list)
    debris: DebrisResult | None = None
    diagnostics: dict[str, DiagnosticEntry] = Field(default_factory=dict)
    unavailable_fields: list[str] = Field(default_factory=list)
    applicability_status: ApplicabilityStatus = ApplicabilityStatus.SUPPORTED
    applicability_summary: dict[str, Any] = Field(default_factory=dict)
    uncertainty_summary: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
