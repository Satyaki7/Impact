"""Component 6: Simulation Job Manager with SQLite Persistence & Multi-Frame SPH Timeline Support.

Manages asynchronous execution of SPH simulations and post-processing using a bounded
CPU thread-pool worker so long 1–15 minute simulations never block FastAPI requests.
Persists all SimulationJobs, Configurations, and NormalizedImpactResults in SQLite so
completed runs and HDF5 timelines survive backend restarts.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
from typing import Any
from uuid import UUID

import h5py
import numpy as np
from sqlalchemy import select

from impacttrace.collision.engine import build_collision_configuration
from impacttrace.config import settings
from impacttrace.experiments.database import SimulationJobRow, create_db_session_factory
from impacttrace.logging_config import get_logger, log_context, log_event
from impacttrace.physics.tillotson import compute_temperatures_array
from impacttrace.postprocess.processor import process_sph_snapshot
from impacttrace.profiles.service import profile_service
from impacttrace.schemas.collision import CollisionConfiguration, CollisionInputRequest
from impacttrace.schemas.common import ErrorCode, ImpactTraceError
from impacttrace.schemas.planet import ProfileCreateRequest
from impacttrace.schemas.result import NormalizedImpactResult
from impacttrace.schemas.simulation import (
    JobEvent,
    JobState,
    SPHRunRequest,
    SimulationJob,
    SimulationMetadata,
    SnapshotProcessRequest,
)
from impacttrace.sph.interface import WorkerExecutionContext
from impacttrace.sph.resolution import plan_simulation_resources
from impacttrace.sph.swift_adapter import swift_adapter
from impacttrace.visualization.telemetry import build_timeline_telemetry_and_scales


logger = get_logger("jobs.manager")


def _stratified_sample_indices(
    mats: np.ndarray,
    body_ids: np.ndarray | None,
    max_display_particles: int,
) -> np.ndarray:
    """Select <= max_display_particles indices stratified by (body_id, material_id).

    Avoids SEAGen radial-shell aliasing from naive `pos[::step]` slicing and guarantees
    the displayed particle count never exceeds `max_display_particles`.
    """
    n = len(mats)
    if n <= max_display_particles:
        return np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(202604)
    if body_ids is not None and len(body_ids) == n:
        keys = body_ids.astype(np.int64) * 100000 + mats.astype(np.int64)
    else:
        keys = mats.astype(np.int64)

    uniq, counts = np.unique(keys, return_counts=True)
    chosen: list[np.ndarray] = []
    remaining = max_display_particles

    for k_idx, (uk, cnt) in enumerate(zip(uniq, counts)):
        group_idx = np.flatnonzero(keys == uk)
        if k_idx == len(uniq) - 1:
            take = min(int(cnt), max(1, remaining))
        else:
            frac = float(cnt) / float(n)
            take = min(int(cnt), max(1, int(round(frac * max_display_particles))))
            take = min(take, max(1, remaining - (len(uniq) - 1 - k_idx)))
        if take >= len(group_idx):
            chosen.append(group_idx)
        else:
            chosen.append(np.sort(rng.choice(group_idx, size=take, replace=False)))
        remaining -= len(chosen[-1])

    idx_all = np.sort(np.concatenate(chosen))
    return idx_all[:max_display_particles]


def _extract_single_frame(
    snapshot_path: str,
    frame_index: int,
    sample_indices: np.ndarray,
) -> dict[str, Any]:
    """Read one HDF5 snapshot at the stratified sample indices."""
    path = Path(snapshot_path)
    with h5py.File(path, "r") as f:
        hdr = f["Header"].attrs
        t_s = float(hdr.get("Time", 0.0))
        box_size = float(np.asarray(hdr.get("BoxSize", [0.0]))[0])
        box_center = np.asarray(
            hdr.get("ImpactTrace_BoxCenter_m", np.array([0.5 * box_size] * 3)),
            dtype=np.float64,
        )
        p0 = f["PartType0"]
        pos = np.asarray(p0["Coordinates"][:], dtype=np.float64) - box_center
        rho = np.asarray(p0["Densities"][:], dtype=np.float64)
        mats = np.asarray(p0["MaterialIDs"][:], dtype=np.int32)
        if "Temperatures" in p0:
            temp_k = np.asarray(p0["Temperatures"][:], dtype=np.float64)
        else:
            u_int = np.asarray(p0["InternalEnergies"][:], dtype=np.float64)
            temp_k = compute_temperatures_array(u_int, rho, mats)

    idx = sample_indices[sample_indices < len(pos)]
    pos_s = pos[idx]
    rho_s = rho[idx]
    temp_s = temp_k[idx]
    r_mags = np.linalg.norm(pos_s, axis=1)
    p95_r = float(np.percentile(r_mags[np.isfinite(r_mags)], 95)) if np.any(np.isfinite(r_mags)) else 1e7

    # Preserve invalid / non-finite particle values as null rather than crashing int cast or fabricating numbers
    temps_out = [
        int(round(float(v))) if (math.isfinite(float(v)) and float(v) > 0.0) else None
        for v in temp_s
    ]
    rhos_out = [
        int(round(float(v))) if (math.isfinite(float(v)) and float(v) > 0.0) else None
        for v in rho_s
    ]
    valid_t = temp_k[np.isfinite(temp_k) & (temp_k > 0.0)]
    valid_r = rho[np.isfinite(rho) & (rho > 0.0)]

    return {
        "frame_index": frame_index,
        "snapshot_name": path.name,
        "time_s": round(t_s, 1),
        "time_hours": round(t_s / 3600.0, 4),
        "positions_m": np.round(np.nan_to_num(pos_s, nan=0.0), -2).tolist(),
        "temperatures_k": temps_out,
        "densities_kg_m3": rhos_out,
        "t_max_k": round(float(np.max(valid_t)), 1) if len(valid_t) else None,
        "rho_max_kg_m3": round(float(np.max(valid_r)), 1) if len(valid_r) else None,
        "p95_extent_m": round(p95_r * 1.15, 1),
    }


def _extract_timeline_manifest(
    snapshot_paths: list[str],
    max_display_particles: int = 12000,
    fallback_n_target: int | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Build lightweight manifest + precomputed target telemetry + fixed color scales."""
    valid_paths = [sp for sp in snapshot_paths if Path(sp).exists()]
    if not valid_paths:
        return {
            "total_particles": 0,
            "displayed_particles": 0,
            "material_ids": [],
            "body_ids": [],
            "scene_scale_m": 1.0e7,
            "frame_count": 0,
            "timestamps_s": [],
            "snapshot_names": [],
            "target_telemetry": None,
            "color_scales": None,
        }, np.zeros(0, dtype=np.int64)

    with h5py.File(valid_paths[0], "r") as f:
        p0 = f["PartType0"]
        mats = np.asarray(p0["MaterialIDs"][:], dtype=np.int32)
        body_ids = np.asarray(p0["BodyIDs"][:], dtype=np.int8) if "BodyIDs" in p0 else None
        total_particles = len(mats)

    sample_idx = _stratified_sample_indices(mats, body_ids, max_display_particles)
    telem_bundle = build_timeline_telemetry_and_scales(
        valid_paths, fallback_n_target=fallback_n_target
    )
    timestamps_s = [float(e["time_s"]) for e in telem_bundle["series"]]
    snap_names = [str(e["snapshot_name"]) for e in telem_bundle["series"]]

    # Estimate robust scene scale from first and last snapshot
    f0 = _extract_single_frame(valid_paths[0], 0, sample_idx)
    f_last = _extract_single_frame(valid_paths[-1], len(valid_paths) - 1, sample_idx)
    scene_scale = max(1.0e7, float(f0["p95_extent_m"]), float(f_last["p95_extent_m"]))

    manifest = {
        "total_particles": total_particles,
        "displayed_particles": int(len(sample_idx)),
        "material_ids": mats[sample_idx].tolist(),
        "body_ids": body_ids[sample_idx].tolist() if body_ids is not None else [],
        "scene_scale_m": round(scene_scale, 1),
        "frame_count": len(valid_paths),
        "timestamps_s": timestamps_s,
        "snapshot_names": snap_names,
        "target_telemetry": {
            "provenance_available": telem_bundle["provenance_available"],
            "bound_remnant_available": telem_bundle["bound_remnant_available"],
            "provenance_source": telem_bundle["provenance_source"],
            "provenance_note": telem_bundle["provenance_note"],
            "series": telem_bundle["series"],
        },
        "color_scales": telem_bundle["color_scales"],
    }
    return manifest, sample_idx


def _extract_timeline_from_snapshots(
    snapshot_paths: list[str],
    max_display_particles: int = 12000,
    fallback_n_target: int | None = None,
) -> dict[str, Any]:
    """Read evolved HDF5 snapshots into a compact, stratified 3D playback timeline with target telemetry."""
    valid_paths = [sp for sp in snapshot_paths if Path(sp).exists()]
    manifest, sample_idx = _extract_timeline_manifest(
        valid_paths, max_display_particles, fallback_n_target=fallback_n_target
    )
    frames: list[dict[str, Any]] = []
    max_extent_m = float(manifest["scene_scale_m"])

    for idx, sp in enumerate(valid_paths):
        fr = _extract_single_frame(sp, idx, sample_idx)
        max_extent_m = max(max_extent_m, float(fr["p95_extent_m"]))
        frames.append(fr)

    return {
        "total_particles": manifest["total_particles"],
        "displayed_particles": manifest["displayed_particles"],
        "material_ids": manifest["material_ids"],
        "body_ids": manifest["body_ids"],
        "scene_scale_m": round(max_extent_m, 1),
        "frame_count": len(frames),
        "target_telemetry": manifest["target_telemetry"],
        "color_scales": manifest["color_scales"],
        "frames": frames,
    }


class SimulationJobManager:
    """Asynchronous local CPU job queue and lifecycle manager backed by SQLite."""

    def __init__(self, max_workers: int = 2, db_url: str | None = None) -> None:
        """Initialize the async SPH job worker pool, SQLite session factory, and reload persisted jobs from disk.

        Args:
            max_workers: Maximum concurrent local SPH worker threads (default 2).
            db_url: Optional SQLAlchemy database URL override.
        """
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="impacttrace-worker"
        )
        self._lock = threading.Lock()
        self._jobs: dict[UUID, SimulationJob] = {}
        self._configs: dict[UUID, CollisionConfiguration] = {}
        self._cancel_flags: dict[UUID, threading.Event] = {}
        self._results: dict[UUID, NormalizedImpactResult] = {}
        self._particle_previews: dict[UUID, dict[str, Any]] = {}
        self._timelines: dict[UUID, dict[str, Any]] = {}
        self._timeline_manifests: dict[UUID, tuple[dict[str, Any], np.ndarray]] = {}
        self._session_factory = create_db_session_factory(db_url)
        self._reload_persisted_jobs()

    def _persist_job(self, job_id: UUID) -> None:
        """Persist current SimulationJob, config, and result to SQLite."""
        with self._lock:
            job = self._jobs.get(job_id)
            cfg = self._configs.get(job_id)
            res = self._results.get(job.result_id) if (job and job.result_id) else None
        if job is None:
            return
        try:
            with self._session_factory() as db:
                row = db.get(SimulationJobRow, str(job.job_id))
                job_json = job.model_dump_json()
                cfg_json = cfg.model_dump_json() if cfg is not None else None
                res_json = res.model_dump_json() if res is not None else None
                if row is None:
                    row = SimulationJobRow(
                        job_id=str(job.job_id),
                        experiment_title=job.experiment_title,
                        experiment_id=str(job.experiment_id) if job.experiment_id else None,
                        solver_id=job.solver_id,
                        state=job.state.value,
                        progress=float(job.progress),
                        job_json=job_json,
                        config_json=cfg_json,
                        result_json=res_json,
                        created_at=job.created_at,
                        updated_at=job.updated_at,
                    )
                    db.add(row)
                else:
                    row.solver_id = job.solver_id
                    row.state = job.state.value
                    row.progress = float(job.progress)
                    row.job_json = job_json
                    if cfg_json is not None:
                        row.config_json = cfg_json
                    if res_json is not None:
                        row.result_json = res_json
                    row.updated_at = job.updated_at
                db.commit()
        except Exception as exc:
            logger.warning(f"Failed to persist job {job_id} to SQLite: {exc}")

    def _reload_persisted_jobs(self) -> None:
        """Reload previously persisted jobs from SQLite on backend startup."""
        try:
            with self._session_factory() as db:
                rows = db.scalars(
                    select(SimulationJobRow).order_by(SimulationJobRow.created_at.desc()).limit(200)
                ).all()
                dirty = False
                for row in rows:
                    try:
                        job = SimulationJob.model_validate_json(row.job_json)
                        if job.state in (
                            JobState.QUEUED,
                            JobState.ASSIGNED,
                            JobState.PREPARING,
                            JobState.RUNNING,
                            JobState.POSTPROCESSING,
                        ):
                            job.state = JobState.FAILED
                            job.error_message = "Interrupted by backend restart before completion."
                            job.updated_at = datetime.now(timezone.utc)
                            row.state = JobState.FAILED.value
                            row.job_json = job.model_dump_json()
                            dirty = True
                        self._jobs[job.job_id] = job
                        self._cancel_flags[job.job_id] = threading.Event()
                        if row.config_json:
                            self._configs[job.job_id] = CollisionConfiguration.model_validate_json(
                                row.config_json
                            )
                        if row.result_json and job.result_id:
                            self._results[job.result_id] = NormalizedImpactResult.model_validate_json(
                                row.result_json
                            )
                    except Exception:
                        continue
                if dirty:
                    db.commit()
        except Exception as exc:
            logger.warning(f"Could not reload persisted simulation jobs: {exc}")

    def _resolve_profiles_and_config(self, req: SPHRunRequest) -> CollisionConfiguration:
        """Resolve target and impactor profiles (inline, UUID, template, or scalar fallback) into a `CollisionConfiguration`.

        Args:
            req: Incoming `SPHRunRequest`.

        Returns:
            Canonical `CollisionConfiguration` with Keplerian approach vectors.
        """
        target = req.target_profile
        if target is None and req.target_profile_id:
            target = profile_service.get_profile(req.target_profile_id)
        if target is None and req.target_template_id:
            target = profile_service.create_from_template(req.target_template_id)
        if target is None:
            sil_t = round(max(0.0, 1.0 - req.target_iron_fraction - req.target_water_fraction), 6)
            target = profile_service.create_profile(
                ProfileCreateRequest(
                    name="SPH Target",
                    mass_earth=req.target_mass_earth,
                    iron_core_fraction=req.target_iron_fraction,
                    silicate_mantle_fraction=sil_t,
                    water_mass_fraction=req.target_water_fraction,
                )
            )

        impactor = req.impactor_profile
        if impactor is None and req.impactor_profile_id:
            impactor = profile_service.get_profile(req.impactor_profile_id)
        if impactor is None and req.impactor_template_id:
            impactor = profile_service.create_from_template(req.impactor_template_id)
        if impactor is None:
            sil_i = round(
                max(0.0, 1.0 - req.impactor_iron_fraction - req.impactor_water_fraction), 6
            )
            impactor = profile_service.create_profile(
                ProfileCreateRequest(
                    name="SPH Impactor",
                    mass_earth=req.impactor_mass_earth,
                    iron_core_fraction=req.impactor_iron_fraction,
                    silicate_mantle_fraction=sil_i,
                    water_mass_fraction=req.impactor_water_fraction,
                )
            )

        return build_collision_configuration(
            CollisionInputRequest(
                speed_value=req.speed_v_esc,
                speed_unit="v_esc_mut",
                impact_angle_deg=req.impact_angle_deg,
                initial_separation_radii=2.2,
                method_request="sph",
            ),
            target=target,
            impactor=impactor,
        )

    def preview_plan(self, req: SPHRunRequest) -> dict[str, Any]:
        """Return automatic particle resolution, duration, and compute estimate before launch."""
        cfg = self._resolve_profiles_and_config(req)
        try:
            plan = plan_simulation_resources(
                cfg,
                fidelity=req.fidelity,
                override_target_particles=req.n_particles_target,
                override_n_snapshots=req.n_snapshots,
            )
        except ValueError as exc:
            raise ImpactTraceError(
                ErrorCode.INVALID_INPUT,
                str(exc),
                field_paths=["fidelity", "n_snapshots"],
            ) from exc
        return {"configuration": cfg.model_dump(), "plan": plan.model_dump()}

    def submit_sph_job(self, req: SPHRunRequest) -> SimulationJob:
        """Validate resource feasibility, persist a queued `SimulationJob`, and schedule background SPH execution.

        Args:
            req: Validated `SPHRunRequest`.

        Returns:
            Newly created `SimulationJob` in `QUEUED` state.

        Raises:
            ImpactTraceError: If particle count, fidelity band, or local RAM/disk feasibility fails.
        """
        if req.n_particles_target and req.n_particles_target > settings.default_sph_max_particles_cpu:
            raise ImpactTraceError(
                ErrorCode.JOB_RESOURCE_DENIED,
                f"Requested {req.n_particles_target} target particles exceeds local CPU limit "
                f"({settings.default_sph_max_particles_cpu}).",
                field_paths=["n_particles_target"],
            )

        cfg = self._resolve_profiles_and_config(req)
        try:
            plan = plan_simulation_resources(
                cfg,
                fidelity=req.fidelity,
                override_target_particles=req.n_particles_target,
                override_n_snapshots=req.n_snapshots,
            )
        except ValueError as exc:
            raise ImpactTraceError(
                ErrorCode.INVALID_INPUT,
                str(exc),
                field_paths=["fidelity", "n_snapshots"],
            ) from exc

        if plan.feasibility_status == "infeasible":
            raise ImpactTraceError(
                ErrorCode.JOB_RESOURCE_DENIED,
                plan.infeasibility_reason
                or "Requested simulation exceeds safe local CPU/RAM/disk capacity.",
                field_paths=["fidelity", "n_particles_target"],
            )

        job = SimulationJob(
            experiment_title=req.experiment_title,
            experiment_id=req.experiment_id,
            atlas_case_id=req.atlas_case_id,
            atlas_record_version=req.atlas_record_version,
            solver_id=plan.solver_id,
            state=JobState.QUEUED,
            progress=0.0,
            simulation_plan=plan.model_dump(),
            events=[
                JobEvent(
                    state=JobState.QUEUED,
                    progress=0.0,
                    message=f"Queued '{req.experiment_title}': {plan.resolution_rationale}",
                )
            ],
        )
        cancel_ev = threading.Event()
        with self._lock:
            self._jobs[job.job_id] = job
            self._configs[job.job_id] = cfg
            self._cancel_flags[job.job_id] = cancel_ev
        self._persist_job(job.job_id)

        log_event(
            logger,
            20,
            f"Submitted SPH job {job.job_id} ({req.experiment_title})",
            job_id=str(job.job_id),
            solver_id=plan.solver_id,
            total_particles=plan.total_particles,
            estimated_runtime_s=plan.estimated_runtime_seconds,
            mode=req.mode,
        )

        self._executor.submit(self._run_job, job.job_id, req, cfg, plan)
        return job

    def _update_state(
        self,
        job_id: UUID,
        state: JobState,
        progress: float,
        message: str,
        error_message: str | None = None,
        log_file: Path | None = None,
        persist: bool = True,
    ) -> None:
        """Thread-safely update job state, progress, event timeline, and append to the per-job log file.

        Args:
            job_id: Target job UUID.
            state: New `JobState`.
            progress: Normalized completion fraction in `[0.0, 1.0]`.
            message: Status message recorded in job events.
            error_message: Optional error description when transitioning to `FAILED`.
            log_file: Optional path to `job.log`.
            persist: If True, flush updated job JSON to SQLite.
        """
        line = f"[{datetime.now().strftime('%H:%M:%S')}] [{state.value.upper()}] ({progress*100:.0f}%) {message}"
        with self._lock:
            job = self._jobs[job_id]
            job.state = state
            job.progress = round(progress, 4)
            job.updated_at = datetime.now(timezone.utc)
            if error_message:
                job.error_message = error_message
            job.events.append(JobEvent(state=state, progress=round(progress, 4), message=message))
            job.logs.append(line)
        if log_file is not None:
            try:
                with log_file.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass
        if persist:
            self._persist_job(job_id)

    def _run_job(self, job_id: UUID, req: SPHRunRequest, cfg: CollisionConfiguration, plan: Any) -> None:
        """Background worker pipeline: generate IC bundle, execute SPH solver, post-process snapshots, and cache timeline.

        Args:
            job_id: Job UUID.
            req: Original `SPHRunRequest`.
            cfg: Canonical `CollisionConfiguration`.
            plan: Approved `SimulationPlan`.
        """
        cancel_ev = self._cancel_flags[job_id]
        settings.ensure_directories()
        scratch = settings.job_scratch_dir / str(job_id)
        scratch.mkdir(parents=True, exist_ok=True)
        job_log = scratch / "job.log"

        with log_context(
            experiment_id=str(req.experiment_id) if req.experiment_id else None,
            job_id=str(job_id),
        ):
            try:
                is_cuda_job = plan.compute_backend == "cuda"
                assigned_worker = "local-cuda-worker-0" if is_cuda_job else "local-cpu-worker-0"
                worker_desc = (
                    f"{assigned_worker} ({plan.solver_label})"
                    if is_cuda_job
                    else f"{assigned_worker} ({plan.cpu_logical_threads} CPU threads)"
                )
                self._update_state(
                    job_id,
                    JobState.ASSIGNED,
                    0.04,
                    f"Assigned to {worker_desc}.",
                    log_file=job_log,
                )
                if cancel_ev.is_set():
                    self._update_state(job_id, JobState.CANCELLED, 0.04, "Cancelled before preparation.", log_file=job_log)
                    return

                self._update_state(
                    job_id,
                    JobState.PREPARING,
                    0.10,
                    f"Generating SPH particles (requested ~{plan.total_particles:,}: {plan.n_particles_target:,} target + "
                    f"{plan.n_particles_impactor:,} impactor) and SWIFT-format HDF5 IC.",
                    log_file=job_log,
                )

                dur_s = float(req.duration_seconds or plan.duration_seconds)
                n_snaps = int(req.n_snapshots or plan.n_snapshots)

                bundle = swift_adapter.prepare(
                    cfg,
                    req,
                    scratch,
                    n_particles_target=plan.n_particles_target,
                    n_particles_impactor=plan.n_particles_impactor,
                    duration_seconds=dur_s,
                )

                meta = SimulationMetadata(
                    requested_particles_total=bundle.requested_particles_total,
                    requested_particles_target=bundle.requested_particles_target,
                    requested_particles_impactor=bundle.requested_particles_impactor,
                    actual_particles_total=bundle.total_particles,
                    actual_particles_target=bundle.actual_particles_target,
                    actual_particles_impactor=bundle.actual_particles_impactor,
                    material_particle_counts=bundle.material_particle_counts,
                    particle_mass_min_kg=bundle.particle_mass_min_kg,
                    particle_mass_max_kg=bundle.particle_mass_max_kg,
                    particle_mass_mean_kg=bundle.particle_mass_mean_kg,
                    particle_mass_ratio_max_min=round(
                        bundle.particle_mass_max_kg / max(bundle.particle_mass_min_kg, 1e-30), 4
                    ),
                    ic_generator=f"{cfg.target.radial_profile.solver if cfg.target.radial_profile else 'hydrostatic'}+SEAGen",
                    ic_format=bundle.ic_format,
                    solver_id=bundle.solver_id,
                    solver_version=bundle.solver_version,
                    output_intervals=n_snaps,
                    cpu_threads_used=int(plan.cpu_logical_threads),
                    warnings=list(cfg.warnings),
                )

                with self._lock:
                    self._jobs[job_id].bundle = bundle
                    self._jobs[job_id].metadata = meta
                self._persist_job(job_id)

                if cancel_ev.is_set():
                    self._update_state(job_id, JobState.CANCELLED, 0.18, "Cancelled after IC preparation.", log_file=job_log)
                    return

                self._update_state(
                    job_id,
                    JobState.RUNNING,
                    0.20,
                    f"Running {plan.solver_label} on {bundle.total_particles:,} actual particles "
                    f"over {dur_s/3600:.2f} hr physical time.",
                    log_file=job_log,
                )

                def _on_sph_progress(frac: float, msg: str, _diag: dict[str, Any]) -> None:
                    """Map solver progress in `[0, 1]` onto the `[0.20, 0.85]` job lifecycle band and record a progress event.

                    Args:
                        frac: Raw solver progress fraction.
                        msg: Status message from the solver.
                        _diag: Instantaneous solver diagnostics dictionary.
                    """
                    mapped_p = 0.20 + 0.65 * min(1.0, max(0.0, frac))
                    self._update_state(job_id, JobState.RUNNING, mapped_p, msg, log_file=job_log, persist=False)

                ctx = WorkerExecutionContext(
                    worker_id=assigned_worker,
                    scratch_dir=scratch,
                    max_threads=plan.cpu_logical_threads,
                    on_log=lambda msg: self._append_log(job_id, msg, job_log),
                    is_cancelled=cancel_ev.is_set,
                )
                manifest = swift_adapter.launch(
                    bundle,
                    req,
                    ctx,
                    duration_seconds=dur_s,
                    n_snapshots=n_snaps,
                    on_progress=_on_sph_progress,
                )

                meta.solver_id = manifest.solver_id
                meta.solver_version = manifest.solver_version
                meta.planned_backend = manifest.planned_backend
                meta.executed_backend = manifest.executed_backend
                meta.fallback_occurred = manifest.fallback_occurred
                meta.fallback_reason = manifest.fallback_reason
                meta.device_name = manifest.device_name
                meta.eos_model = manifest.eos_model
                meta.hydro_formulation = manifest.hydro_formulation
                meta.gravity_method = manifest.gravity_method
                meta.steps_completed = manifest.steps_completed
                meta.sim_duration_s = manifest.sim_duration_s
                meta.total_snapshots = len(manifest.snapshot_paths)
                meta.snapshot_timestamps_s = manifest.snapshot_timestamps_s
                meta.wall_seconds = manifest.wall_seconds
                meta.peak_memory_mb = manifest.peak_memory_mb
                meta.storage_mb = manifest.storage_mb

                with self._lock:
                    self._jobs[job_id].solver_id = manifest.solver_id
                    self._jobs[job_id].output_manifest = manifest
                    self._jobs[job_id].metadata = meta
                    self._jobs[job_id].snapshot_count = len(manifest.snapshot_paths)
                self._persist_job(job_id)

                if cancel_ev.is_set():
                    self._update_state(job_id, JobState.CANCELLED, 0.85, "Cancelled before post-processing.", log_file=job_log)
                    return

                if manifest.snapshot_paths:
                    final_snap = manifest.snapshot_paths[-1]
                    initial_snap = manifest.snapshot_paths[0]
                    self._update_state(
                        job_id,
                        JobState.POSTPROCESSING,
                        0.88,
                        f"Running gravitational remnant + bound-disk separation & conservation audit on {Path(final_snap).name}.",
                        log_file=job_log,
                    )
                    norm_result, preview = process_sph_snapshot(
                        SnapshotProcessRequest(snapshot_path=final_snap),
                        initial_mass_kg=bundle.total_mass_kg,
                        requested_mass_kg=bundle.requested_total_mass_kg,
                        initial_snapshot_path=initial_snap,
                    )
                    norm_result.provenance["solver_id"] = manifest.solver_id
                    norm_result.provenance["solver_version"] = manifest.solver_version
                    norm_result.provenance["planned_backend"] = manifest.planned_backend
                    norm_result.provenance["executed_backend"] = manifest.executed_backend
                    norm_result.provenance["fallback_occurred"] = manifest.fallback_occurred
                    if manifest.fallback_reason:
                        norm_result.provenance["fallback_reason"] = manifest.fallback_reason
                    if manifest.device_name:
                        norm_result.provenance["device_name"] = manifest.device_name
                    norm_result.provenance["ic_format"] = bundle.ic_format
                    norm_result.provenance["eos_model"] = manifest.eos_model
                    norm_result.provenance["hydro_formulation"] = manifest.hydro_formulation
                    norm_result.provenance["gravity_method"] = manifest.gravity_method
                    norm_result.provenance["actual_particles_total"] = bundle.total_particles
                    norm_result.provenance["steps_completed"] = manifest.steps_completed
                    norm_result.provenance["wall_seconds"] = manifest.wall_seconds
                    norm_result.provenance["snapshot_count"] = len(manifest.snapshot_paths)
                    if manifest.relative_energy_drift is not None:
                        norm_result.provenance["relative_energy_drift"] = manifest.relative_energy_drift
                    if not manifest.solver_executed:
                        norm_result.warnings.append(
                            "Hydrodynamic time-evolution solver was NOT executed (prepare_bundle_only mode); "
                            "post-processing inspected the t=0 initial-condition HDF5 snapshot."
                        )

                    self._update_state(
                        job_id,
                        JobState.POSTPROCESSING,
                        0.95,
                        f"Indexing {len(manifest.snapshot_paths)} real HDF5 snapshots for interactive 3D playback.",
                        log_file=job_log,
                    )
                    n_tar_fallback = bundle.actual_particles_target if bundle and bundle.actual_particles_target > 0 else None
                    tl_manifest, sample_idx = _extract_timeline_manifest(
                        manifest.snapshot_paths, fallback_n_target=n_tar_fallback
                    )
                    # Only eagerly build full JSON timeline when <= 45 frames; Research Mode streams frames lazily!
                    timeline = (
                        _extract_timeline_from_snapshots(
                            manifest.snapshot_paths, fallback_n_target=n_tar_fallback
                        )
                        if len(manifest.snapshot_paths) <= 45
                        else None
                    )

                    with self._lock:
                        self._results[norm_result.result_id] = norm_result
                        self._particle_previews[job_id] = preview
                        self._timeline_manifests[job_id] = (tl_manifest, sample_idx)
                        if timeline is not None:
                            self._timelines[job_id] = timeline
                        self._jobs[job_id].result_id = norm_result.result_id

                self._update_state(
                    job_id,
                    JobState.SUCCEEDED,
                    1.0,
                    f"Simulation complete ({bundle.total_particles:,} particles, {len(manifest.snapshot_paths)} HDF5 snapshots, SHA-256 verified).",
                    log_file=job_log,
                )
            except Exception as exc:
                logger.exception(f"SPH job {job_id} failed: {exc}")
                self._update_state(
                    job_id,
                    JobState.FAILED,
                    1.0,
                    f"Job failed: {exc}",
                    error_message=str(exc),
                    log_file=job_log,
                )

    def _append_log(self, job_id: UUID, msg: str, log_file: Path | None = None) -> None:
        """Append a timestamped solver log line to both in-memory job logs and `job.log` on disk.

        Args:
            job_id: Job UUID.
            message: Raw solver output line.
            log_file: Path to the persistent `job.log` file.
        """
        line = f"[{datetime.now().strftime('%H:%M:%S')}] [SOLVER] {msg}"
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].logs.append(line)
        if log_file is not None:
            try:
                with log_file.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass

    def cancel_job(self, job_id: UUID) -> SimulationJob:
        """Signal cancellation for an active SPH job and mark it `CANCELLED` if still queued.

        Args:
            job_id: Job UUID to cancel.

        Returns:
            Updated `SimulationJob` record.

        Raises:
            ImpactTraceError: If `job_id` does not exist (HTTP 404).
        """
        with self._lock:
            if job_id not in self._jobs:
                raise ImpactTraceError(
                    ErrorCode.ARTIFACT_MISSING,
                    f"Job '{job_id}' not found.",
                    http_status=404,
                )
            self._cancel_flags[job_id].set()
            job = self._jobs[job_id]
            if job.state in (JobState.QUEUED, JobState.ASSIGNED):
                job.state = JobState.CANCELLED
                job.updated_at = datetime.now(timezone.utc)
                job.events.append(
                    JobEvent(state=JobState.CANCELLED, progress=job.progress, message="Cancelled by user.")
                )
        self._persist_job(job_id)
        return job

    def get_job(self, job_id: UUID) -> SimulationJob | None:
        """Retrieve a `SimulationJob` by UUID from the manager cache.

        Args:
            job_id: Job UUID.

        Returns:
            Matching `SimulationJob`, or `None` if unknown.
        """
        with self._lock:
            return self._jobs.get(job_id)

    def get_config(self, job_id: UUID) -> CollisionConfiguration | None:
        """Retrieve the canonical `CollisionConfiguration` associated with a job UUID.

        Args:
            job_id: Job UUID.

        Returns:
            Stored `CollisionConfiguration`, or `None` if unavailable.
        """
        with self._lock:
            return self._configs.get(job_id)

    def list_jobs(self) -> list[SimulationJob]:
        """Return all known simulation jobs sorted newest-first by creation timestamp.

        Returns:
            List of `SimulationJob` records.
        """
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get_result(self, result_id: UUID) -> NormalizedImpactResult | None:
        """Retrieve a post-processed `NormalizedImpactResult` by result UUID.

        Args:
            result_id: Result UUID linked from a completed job.

        Returns:
            `NormalizedImpactResult`, or `None` if not found.
        """
        with self._lock:
            return self._results.get(result_id)

    def get_particle_preview(self, job_id: UUID) -> dict[str, Any] | None:
        """Retrieve the downsampled final-state 3D particle preview dictionary for a completed job.

        Args:
            job_id: Job UUID.

        Returns:
            Preview dictionary, or `None` if not yet computed.
        """
        with self._lock:
            return self._particle_previews.get(job_id)

    def has_timeline(self, job_id: UUID) -> bool:
        """Return True if a completed job has readable HDF5 snapshots available for 3D timeline playback.

        Args:
            job_id: Job UUID.
        """
        with self._lock:
            if job_id in self._timelines or job_id in self._timeline_manifests:
                return True
            job = self._jobs.get(job_id)
        return bool(job and job.output_manifest and job.output_manifest.snapshot_paths)

    def get_timeline_manifest(self, job_id: UUID) -> dict[str, Any] | None:
        """Return or lazily build the lightweight timeline manifest (static material/body IDs, target telemetry, fixed color scales).

        Args:
            job_id: Job UUID.

        Returns:
            Manifest dictionary, or `None` if no valid snapshots exist.
        """
        with self._lock:
            cached = self._timeline_manifests.get(job_id)
            if cached is not None:
                return cached[0]
            job = self._jobs.get(job_id)
        if job is None or not job.output_manifest or not job.output_manifest.snapshot_paths:
            return None
        n_tar_fb = job.bundle.actual_particles_target if (job.bundle and job.bundle.actual_particles_target > 0) else None
        manifest, sample_idx = _extract_timeline_manifest(
            job.output_manifest.snapshot_paths, fallback_n_target=n_tar_fb
        )
        with self._lock:
            self._timeline_manifests[job_id] = (manifest, sample_idx)
        return manifest

    def get_timeline_frame(self, job_id: UUID, frame_idx: int) -> dict[str, Any] | None:
        """Read one stratified 3D particle frame (positions, temperatures, densities) on demand for lazy playback.

        Args:
            job_id: Job UUID.
            frame_idx: Zero-based snapshot index.

        Returns:
            Frame payload dictionary, or `None` if out of range.
        """
        manifest = self.get_timeline_manifest(job_id)
        if manifest is None:
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            _, sample_idx = self._timeline_manifests[job_id]
        if job is None or not job.output_manifest:
            return None
        paths = [sp for sp in job.output_manifest.snapshot_paths if Path(sp).exists()]
        if frame_idx < 0 or frame_idx >= len(paths):
            return None
        return _extract_single_frame(paths[frame_idx], frame_idx, sample_idx)

    def get_timeline(self, job_id: UUID) -> dict[str, Any] | None:
        """Return the complete multi-frame 3D playback timeline, target-body telemetry, and fixed color scales for a job.

        Args:
            job_id: Job UUID.

        Returns:
            Complete timeline dictionary, or `None` if snapshots are not ready.
        """
        with self._lock:
            cached = self._timelines.get(job_id)
            if cached is not None:
                return cached
            job = self._jobs.get(job_id)
        if job is None or not job.output_manifest or not job.output_manifest.snapshot_paths:
            return None
        n_tar_fb = job.bundle.actual_particles_target if (job.bundle and job.bundle.actual_particles_target > 0) else None
        timeline = _extract_timeline_from_snapshots(
            job.output_manifest.snapshot_paths, fallback_n_target=n_tar_fb
        )
        with self._lock:
            self._timelines[job_id] = timeline
        return timeline


job_manager = SimulationJobManager(max_workers=settings.max_concurrent_jobs)
