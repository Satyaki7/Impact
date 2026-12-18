"""Schemas for Component 9: Visualization Data Engine."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from impacttrace.schemas.common import MethodLabel


class PlanetLayerMesh(BaseModel):
    name: str
    material: str
    eos_id: str
    inner_radius_m: float
    outer_radius_m: float
    normalized_inner_r: float
    normalized_outer_r: float
    mass_fraction: float
    color_hex: str


class PlanetVisualizationPayload(BaseModel):
    method: MethodLabel = MethodLabel.STRUCTURE_MODEL
    profile_name: str
    total_radius_m: float
    scale_units_per_m: float
    layers: list[PlanetLayerMesh]
    radial_profile_chart: dict[str, list[float]] | None = None


class SchematicBodyState(BaseModel):
    body_id: str
    label: str
    radius_scene: float
    position_scene: list[float]
    velocity_scene: list[float]
    iron_fraction: float
    water_fraction: float = 0.0
    color_hex: str
    core_color_hex: str = "#b87333"
    mass_earth: float


class CollisionVisualizationPayload(BaseModel):
    render_mode: Literal["ml_schematic", "sph_actual"]
    is_actual_simulation: bool
    evidence_badge: str
    evidence_disclaimer: str
    method: MethodLabel
    frame: str = "center_of_mass"
    scale_km_per_scene_unit: float
    collision_regime: str
    initial_bodies: list[SchematicBodyState]
    post_impact_bodies: list[SchematicBodyState]
    trajectory_points: dict[str, list[list[float]]]
    debris_cloud_seed: int = 42
    debris_particle_count: int = 0
    debris_mass_fraction: float = 0.0
    debris_disk_candidate: bool = False
    sph_particles: dict[str, Any] | None = None
    material_legend: list[dict[str, str]] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
