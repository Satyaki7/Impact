"""Schemas for Component 2: Planet Profile and Composition System."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator

from impacttrace.schemas.common import MethodLabel, Quantity, SCHEMA_VERSION


class Layer(BaseModel):
    name: str
    material: str  # e.g. "iron", "silicate", "water", "atmosphere"
    mass_fraction: float = Field(ge=0.0, le=1.0)
    eos_id: str  # e.g. "ANEOS_iron", "ANEOS_forsterite", "Til_iron", "Til_granite", "AQUA"
    inner_radius_m: float | None = None
    outer_radius_m: float | None = None
    color_hex: str | None = None


class RadialProfile(BaseModel):
    """Radial interior structure arrays in SI units."""

    radii_m: list[float]
    density_kg_m3: list[float]
    pressure_pa: list[float]
    temperature_k: list[float]
    internal_energy_j_kg: list[float] | None = None
    enclosed_mass_kg: list[float]
    material_ids: list[int]
    method: MethodLabel = MethodLabel.STRUCTURE_MODEL
    solver: str = "analytic_layered"
    converged: bool = True
    convergence_note: str | None = None


class BodyProfile(BaseModel):
    schema_version: str = SCHEMA_VERSION
    profile_id: UUID = Field(default_factory=uuid4)
    revision: int = 1
    name: str
    planet_class: str = "Rocky / Differentiated"
    archetype_note: str | None = None
    total_mass: Quantity
    radius: Quantity
    mean_density: Quantity
    surface_gravity: Quantity
    escape_velocity: Quantity
    moment_of_inertia_factor: float = Field(default=0.33, ge=0.0, le=0.67)
    layers: list[Layer]
    iron_core_fraction: float = Field(ge=0.0, le=1.0)
    silicate_mantle_fraction: float = Field(ge=0.0, le=1.0)
    water_mass_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    atmosphere_mass_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    rotation_period_hours: float | None = None
    spin_fraction_critical: float = Field(default=0.0, ge=0.0, le=1.0)
    rotation_vector_rad_s: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    surface_temperature_k: float = Field(default=300.0, gt=0.0)
    radial_profile: RadialProfile | None = None
    structure_artifact_id: UUID | None = None
    generator: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def _validate_fractions(self) -> "BodyProfile":
        """Validate that iron, silicate, water, and atmosphere mass fractions sum to 1.0 within 1e-3.

        Returns:
            The validated `ProfileCreateRequest` instance.

        Raises:
            ValueError: If the layer mass fractions do not sum to 1.0.
        """
        total = (
            self.iron_core_fraction
            + self.silicate_mantle_fraction
            + self.water_mass_fraction
            + self.atmosphere_mass_fraction
        )
        if abs(total - 1.0) > 1e-3:
            raise ValueError(
                f"Composition fractions must sum to 1.0 (got {total:.4f})."
            )
        return self


class ProfileCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    mass_earth: float = Field(gt=0.0, le=50.0)
    iron_core_fraction: float = Field(default=0.30, ge=0.0, le=1.0)
    silicate_mantle_fraction: float = Field(default=0.70, ge=0.0, le=1.0)
    water_mass_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    atmosphere_mass_fraction: float = Field(default=0.0, ge=0.0, le=0.5)
    core_eos: str = "Til_iron"
    mantle_eos: str = "Til_granite"
    water_eos: str = "Til_water"
    spin_fraction_critical: float = Field(default=0.0, ge=0.0, le=0.95)
    rotation_axis: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])
    surface_temperature_k: float = Field(default=300.0, gt=0.0, le=10000.0)
    use_woma_solver: bool = True
    num_profile_points: int = Field(default=200, ge=20, le=2000)


class ObservedProperty(BaseModel):
    name: str
    value: str
    uncertainty: str | None = None
    source: str


class PlanetTemplate(BaseModel):
    template_id: str
    name: str
    category: str = "Solar System"
    description: str
    archetype_disclaimer: str
    observed_properties: list[ObservedProperty] = Field(default_factory=list)
    modelled_assumptions: list[str] = Field(default_factory=list)
    request: ProfileCreateRequest
    suggested_use: str
