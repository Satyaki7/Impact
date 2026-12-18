"""Managed SPH simulation job, SSE progress, timeline playback, and post-processing endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.responses import Response, StreamingResponse
import numpy as np

from impacttrace.config import settings
from impacttrace.experiments.service import experiment_service
from impacttrace.jobs.manager import job_manager
from impacttrace.postprocess.processor import process_sph_snapshot
from impacttrace.schemas.common import ErrorCode, ImpactTraceError
from impacttrace.schemas.simulation import JobState, SPHRunRequest, SnapshotProcessRequest

router = APIRouter(tags=["simulations"])


@router.post("/simulation-jobs/plan")
def plan_simulation_job(req: SPHRunRequest):
    """POST `/api/v1/simulation-jobs/plan`: preview the hardware-calibrated SPH resource plan and check feasibility."""
    return job_manager.preview_plan(req)


@router.post("/simulation-jobs", status_code=202)
def submit_simulation_job(req: SPHRunRequest):
    """POST `/api/v1/simulation-jobs`: validate and queue an asynchronous SPH collision simulation (HTTP 202)."""
    return job_manager.submit_sph_job(req)


@router.get("/simulation-jobs")
def list_simulation_jobs():
    """List simulation jobs."""
    return job_manager.list_jobs()


@router.get("/jobs/{job_id}")
def get_job(job_id: UUID):
    """GET `/api/v1/jobs/{job_id}`: return job status, progress, metadata, post-processed result, and timeline readiness."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise ImpactTraceError(ErrorCode.ARTIFACT_MISSING, f"Job {job_id} not found.", http_status=404)
    result = job_manager.get_result(job.result_id) if job.result_id else None
    particles = job_manager.get_particle_preview(job_id)
    has_timeline = job_manager.has_timeline(job_id)
    return {
        "job": job,
        "result": result,
        "sph_particles": particles,
        "has_timeline": has_timeline,
    }


@router.get("/jobs/{job_id}/timeline")
def get_job_timeline(job_id: UUID):
    """GET `/api/v1/jobs/{job_id}/timeline`: return all stratified 3D SPH frames, target-only telemetry, and fixed color scales."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise ImpactTraceError(ErrorCode.ARTIFACT_MISSING, f"Job {job_id} not found.", http_status=404)
    timeline = job_manager.get_timeline(job_id)
    if timeline is None:
        raise ImpactTraceError(
            ErrorCode.ARTIFACT_MISSING,
            f"Timeline snapshots not yet ready for job {job_id} (state={job.state.value}).",
            http_status=404,
        )
    return {"job_id": str(job_id), "solver_id": job.solver_id, "timeline": timeline}


@router.get("/jobs/{job_id}/timeline/manifest")
def get_job_timeline_manifest(job_id: UUID):
    """GET `/api/v1/jobs/{job_id}/timeline/manifest`: return lightweight timeline metadata, target telemetry, and fixed color scales for lazy frame loading."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise ImpactTraceError(ErrorCode.ARTIFACT_MISSING, f"Job {job_id} not found.", http_status=404)
    manifest = job_manager.get_timeline_manifest(job_id)
    if manifest is None:
        raise ImpactTraceError(
            ErrorCode.ARTIFACT_MISSING,
            f"Timeline manifest not yet ready for job {job_id} (state={job.state.value}).",
            http_status=404,
        )
    return {"job_id": str(job_id), "solver_id": job.solver_id, "manifest": manifest}


@router.get("/jobs/{job_id}/timeline/frames/{frame_idx}")
def get_job_timeline_frame(job_id: UUID, frame_idx: int):
    """GET `/api/v1/jobs/{job_id}/timeline/frames/{frame_idx}`: fetch one stratified 3D SPH particle snapshot frame by index."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise ImpactTraceError(ErrorCode.ARTIFACT_MISSING, f"Job {job_id} not found.", http_status=404)
    frame = job_manager.get_timeline_frame(job_id, frame_idx)
    if frame is None:
        raise ImpactTraceError(
            ErrorCode.ARTIFACT_MISSING,
            f"Timeline frame {frame_idx} not available for job {job_id}.",
            http_status=404,
        )
    return {"job_id": str(job_id), "frame": frame}


@router.get("/jobs/{job_id}/timeline/frames/{frame_idx}.bin")
def get_job_timeline_frame_binary(job_id: UUID, frame_idx: int):
    """GET `/api/v1/jobs/{job_id}/timeline/frames/{frame_idx}.bin`: stream compact Float32Array binary frame bytes for 60 FPS WebGL playback."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise ImpactTraceError(ErrorCode.ARTIFACT_MISSING, f"Job {job_id} not found.", http_status=404)
    frame = job_manager.get_timeline_frame(job_id, frame_idx)
    if frame is None:
        raise ImpactTraceError(
            ErrorCode.ARTIFACT_MISSING,
            f"Timeline frame {frame_idx} not available for job {job_id}.",
            http_status=404,
        )
    pos = np.asarray(frame["positions_m"], dtype=np.float32).ravel()
    temps = np.asarray(
        [np.nan if v is None else float(v) for v in frame["temperatures_k"]],
        dtype=np.float32,
    )
    rhos = np.asarray(
        [np.nan if v is None else float(v) for v in frame["densities_kg_m3"]],
        dtype=np.float32,
    )
    payload = np.concatenate([pos, temps, rhos]).tobytes()
    return Response(
        content=payload,
        media_type="application/octet-stream",
        headers={
            "X-Particle-Count": str(len(temps)),
            "X-Frame-Time-S": str(frame["time_s"]),
            "X-Frame-Index": str(frame_idx),
        },
    )


@router.post("/jobs/{job_id}/save-experiment")
def save_job_as_experiment(job_id: UUID, title: str | None = None):
    """POST `/api/v1/jobs/{job_id}/save-experiment`: link and save a completed SPH simulation job as a persisted experiment record."""
    from impacttrace.schemas.experiment import ExperimentRecord

    job = job_manager.get_job(job_id)
    cfg = job_manager.get_config(job_id)
    if job is None or cfg is None:
        raise ImpactTraceError(ErrorCode.ARTIFACT_MISSING, f"Job {job_id} not found.", http_status=404)
    res = job_manager.get_result(job.result_id) if job.result_id else None
    rec = ExperimentRecord(
        title=title or job.experiment_title,
        description=f"Real SPH Simulation ({job.solver_id}, {job.bundle.total_particles if job.bundle else 0} particles)",
        tags=["sph", job.solver_id],
        config_hash=cfg.config_hash,
        configuration=cfg,
        result=res,
        notes=f"Linked to Simulation Job {job_id}",
    )
    return experiment_service.save_record(rec)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: UUID):
    """POST `/api/v1/jobs/{job_id}/cancel`: request cooperative cancellation of a queued or running SPH simulation."""
    return job_manager.cancel_job(job_id)


@router.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: UUID, request: Request):
    """Server-Sent Events (SSE) progress stream for a simulation job."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise ImpactTraceError(ErrorCode.ARTIFACT_MISSING, f"Job {job_id} not found.", http_status=404)

    async def event_gen():
        """Event gen."""
        sent = 0
        while True:
            if await request.is_disconnected():
                break
            cur = job_manager.get_job(job_id)
            if cur is None:
                break
            while sent < len(cur.events):
                ev = cur.events[sent]
                yield f"data: {json.dumps(ev.model_dump(mode='json'))}\n\n"
                sent += 1
            if cur.state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED):
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


def _validate_snapshot_path(raw_path: str) -> Path:
    """Enforce path confinement inside ImpactTrace data_dir or project_root."""
    resolved = Path(raw_path).resolve()
    allowed_roots = [
        settings.data_dir.resolve(),
        settings.project_root.resolve(),
    ]
    if not any(resolved == root or root in resolved.parents for root in allowed_roots):
        raise ImpactTraceError(
            ErrorCode.INVALID_INPUT,
            f"Snapshot path '{raw_path}' is outside allowed ImpactTrace data/project directories.",
            field_paths=["snapshot_path"],
            http_status=403,
        )
    return resolved


@router.post("/postprocess/snapshot")
def postprocess_snapshot(req: SnapshotProcessRequest):
    """POST `/api/v1/postprocess/snapshot`: run iterative gravitational remnant binding on a path-confined HDF5 snapshot."""
    _validate_snapshot_path(req.snapshot_path)
    result, preview = process_sph_snapshot(req)
    return {"result": result, "sph_particles": preview}
