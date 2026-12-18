"""Schemas for Component 3: Collision Configuration Engine."""

from __future__ import annotations

from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from impacttrace.schemas.common import Quantity, SCHEMA_VERSION
from impacttrace.schemas.planet import BodyProfile


class CollisionInputRequest(BaseModel):
    target_profile_id: UUID | None = None
    impactor_profile_id: UUID | None = None
    target_profile: BodyProfile | None = None
    impactor_profile: BodyProfile | None = None
    speed_value: float = Field(gt=0.0)
    speed_unit: str = "v_esc_mut"  # "v_esc_mut", "km/s", "m/s"
    speed_convention: Literal["mutual_escape_multiple", "contact_speed", "v_infinity"] = (
        "mutual_escape_multiple"
    )
    impact_parameter: float | None = Field(default=None, ge=0.0, le=1.0)
    impact_angle_deg: float | None = Field(default=None, ge=0.0, le=90.0)
    geometry_convention: Literal["contact_sin_alpha", "asymptotic_b_inf"] = (
        "contact_sin_alpha"
    )
    initial_separation_radii: float = Field(default=5.0, ge=1.0, le=50.0)
    direction_unit_vector: list[float] = Field(default_factory=lambda: [-1.0, 0.0, 0.0])
    frame: Literal["center_of_mass", "target_rest"] = "center_of_mass"
    method_request: Literal["prediction", "sph", "compare"] = "prediction"
    preferred_model_id: str | None = None


class DerivedCollisionKinematics(BaseModel):
    target_mass_earth: float
    impactor_mass_earth: float
    total_mass_earth: float
    mass_ratio_gamma: float
    reduced_mass_kg: float
    target_radius_m: float
    impactor_radius_m: float
    sum_radii_m: float
    initial_separation_m: float
    mutual_escape_velocity_m_s: float
    contact_speed_m_s: float
    v_infinity_m_s: float
    normalized_impact_velocity: float
    impact_parameter_b: float
    impact_angle_deg: float
    specific_impact_energy_j_kg: float
    impact_kinetic_energy_j: float
    initial_gravitational_potential_j: float
    target_pos_m: list[float]
    target_vel_m_s: list[float]
    impactor_pos_m: list[float]
    impactor_vel_m_s: list[float]
    total_linear_momentum_kg_m_s: list[float]
    orbital_angular_momentum_kg_m2_s: list[float]
    time_to_contact_s: float | None = None
    keplerian_approach: bool = True
    canonical_gamma_le_1: float | None = None
    swapped_roles_for_target_ordering: bool = False


class CollisionConfiguration(BaseModel):
    schema_version: str = SCHEMA_VERSION
    config_id: UUID = Field(default_factory=uuid4)
    config_hash: str
    target: BodyProfile
    impactor: BodyProfile
    kinematics: DerivedCollisionKinematics
    geometry_convention: str
    speed_convention: str
    frame: str
    method_request: Literal["prediction", "sph", "compare"] = "prediction"
    warnings: list[str] = Field(default_factory=list)
