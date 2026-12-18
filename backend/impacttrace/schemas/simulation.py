"""Schemas for Components 5, 6, and 7: SPH Adapter, Simulation Job Manager, Post-Processing."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from impacttrace.schemas.common import ArtifactRef, SCHEMA_VERSION
from impacttrace.schemas.planet import BodyProfile


class JobState(str, Enum):
    QUEUED = "queued"
    ASSIGNED = "assigned"
    PREPARING = "preparing"
    RUNNING = "running"
    POSTPROCESSING = "postprocessing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SPHRunRequest(BaseModel):
    experiment_title: str = Field(default="Planetary Collision Simulation", max_length=160)
    experiment_id: UUID | None = None
    target_profile_id: UUID | None = None
    impactor_profile_id: UUID | None = None
    target_template_id: str | None = None
    impactor_template_id: str | None = None
    target_profile: BodyProfile | None = None
    impactor_profile: BodyProfile | None = None
    target_mass_earth: float = Field(default=1.0, gt=0.0, le=20.0)
    impactor_mass_earth: float = Field(default=0.11, gt=0.0, le=20.0)
    target_iron_fraction: float = Field(default=0.30, ge=0.0, le=1.0)
    impactor_iron_fraction: float = Field(default=0.30, ge=0.0, le=1.0)
    target_water_fraction: float = Field(default=0.0, ge=0.0, le=0.6)
    impactor_water_fraction: float = Field(default=0.0, ge=0.0, le=0.6)
    speed_v_esc: float = Field(default=1.15, gt=0.0, le=30.0)
    impact_angle_deg: float = Field(default=45.0, ge=0.0, le=90.0)
    fidelity: Literal["high", "higher", "research"] = "high"
    atlas_case_id: str | None = Field(default=None, pattern=r"^CASE-\d{2}$")
    atlas_record_version: str | None = None
    n_particles_target: int | None = Field(default=None, ge=200, le=1_000_000)
    duration_seconds: float | None = Field(default=None, gt=0.0)
    n_snapshots: int | None = Field(default=None, ge=4, le=200)
    snapshot_interval_seconds: float = Field(default=900.0, gt=0.0)
    solver_id: Literal["auto", "swift_planetary", "numba_planetary_sph", "cuda_planetary_sph"] = "auto"
    mode: Literal[
        "auto_sph", "prepare_bundle_only", "run_if_solver_available", "import_snapshot"
    ] = "auto_sph"
    import_snapshot_path: str | None = None


class SimulationMetadata(BaseModel):
    """Canonical single-source-of-truth simulation metadata returned by actual execution."""

    requested_particles_total: int = 0
    requested_particles_target: int = 0
    requested_particles_impactor: int = 0
    actual_particles_total: int = 0
    actual_particles_target: int = 0
    actual_particles_impactor: int = 0
    material_particle_counts: dict[str, int] = Field(default_factory=dict)
    particle_mass_min_kg: float = 0.0
    particle_mass_max_kg: float = 0.0
    particle_mass_mean_kg: float = 0.0
    particle_mass_ratio_max_min: float = 1.0
    ic_generator: str = "WoMa+SEAGen"
    ic_format: str = "swift_hdf5_v1"
    solver_id: str = "numba_planetary_sph"
    solver_version: str = "2.0.0"
    planned_backend: Literal["cuda", "cpu", "swift"] = "cpu"
    executed_backend: Literal["cuda", "cpu", "swift"] = "cpu"
    fallback_occurred: bool = False
    fallback_reason: str | None = None
    device_name: str | None = None
    eos_model: str = "Tillotson+u_cold"
    hydro_formulation: str = "Wendland-C2 grad-h + Monaghan-Balsara AV"
    gravity_method: str = "Barnes-Hut Octree (theta=0.5)"
    steps_completed: int = 0
    sim_duration_s: float = 0.0
    output_intervals: int = 0
    total_snapshots: int = 0
    snapshot_timestamps_s: list[float] = Field(default_factory=list)
    wall_seconds: float = 0.0
    cpu_threads_used: int = 1
    peak_memory_mb: float | None = None
    storage_mb: float | None = None
    particles_removed: int = 0
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class RunBundle(BaseModel):
    bundle_id: UUID = Field(default_factory=uuid4)
    solver_id: str
    solver_version: str
    ic_format: str = "swift_hdf5_v1"
    eos_registry_entries: list[str]
    ic_hdf5_path: str
    config_yaml_path: str
    requested_particles_total: int = 0
    requested_particles_target: int = 0
    requested_particles_impactor: int = 0
    total_particles: int
    actual_particles_target: int = 0
    actual_particles_impactor: int = 0
    material_particle_counts: dict[str, int] = Field(default_factory=dict)
    particle_mass_min_kg: float = 0.0
    particle_mass_max_kg: float = 0.0
    particle_mass_mean_kg: float = 0.0
    total_mass_kg: float
    requested_total_mass_kg: float | None = None
    com_position_m: list[float]
    total_momentum_kg_m_s: list[float]
    material_mass_fractions: dict[str, float]
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    ic_validation_passed: bool = True
    notes: list[str] = Field(default_factory=list)


class OutputManifest(BaseModel):
    bundle_id: UUID
    solver_id: str
    solver_version: str = "2.0.0"
    planned_backend: Literal["cuda", "cpu", "swift"] = "cpu"
    executed_backend: Literal["cuda", "cpu", "swift"] = "cpu"
    fallback_occurred: bool = False
    fallback_reason: str | None = None
    device_name: str | None = None
    solver_executed: bool
    eos_model: str = "Tillotson+u_cold"
    hydro_formulation: str = "Price-2012 + Balsara-1995"
    gravity_method: str = "Direct softened self-gravity"
    snapshot_paths: list[str] = Field(default_factory=list)
    snapshot_timestamps_s: list[float] = Field(default_factory=list)
    statistics_path: str | None = None
    log_path: str | None = None
    steps_completed: int = 0
    sim_duration_s: float = 0.0
    wall_seconds: float = 0.0
    peak_memory_mb: float | None = None
    storage_mb: float | None = None
    relative_energy_drift: float | None = None
    relative_angular_momentum_drift: float | None = None
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class JobEvent(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    state: JobState
    progress: float = Field(ge=0.0, le=1.0)
    message: str


class SimulationJob(BaseModel):
    schema_version: str = SCHEMA_VERSION
    job_id: UUID = Field(default_factory=uuid4)
    experiment_title: str = "Planetary Collision Simulation"
    experiment_id: UUID | None = None
    atlas_case_id: str | None = None
    atlas_record_version: str | None = None
    solver_id: str
    state: JobState = JobState.QUEUED
    progress: float = 0.0
    worker_id: str = "local-cpu-worker-0"
    attempt: int = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    simulation_plan: dict[str, Any] | None = None
    metadata: SimulationMetadata | None = None
    bundle: RunBundle | None = None
    output_manifest: OutputManifest | None = None
    result_id: UUID | None = None
    snapshot_count: int = 0
    events: list[JobEvent] = Field(default_factory=list)
    error_message: str | None = None
    logs: list[str] = Field(default_factory=list)


class SnapshotProcessRequest(BaseModel):
    snapshot_path: str
    binding_algorithm: Literal["iterative_self_gravity", "point_mass_approx"] = (
        "iterative_self_gravity"
    )
    min_remnant_particles: int = Field(default=20, ge=5)
    softening_length_m: float | None = Field(default=None, gt=0.0)
    frame: Literal["center_of_mass", "snapshot_native"] = "center_of_mass"
