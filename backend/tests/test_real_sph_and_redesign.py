"""Tests for the redesigned real Planetary SPH solver, auto-resolution planner, documented templates, and logging."""

from __future__ import annotations

import time
import numpy as np

from impacttrace.collision.engine import build_collision_configuration
from impacttrace.jobs.manager import SimulationJobManager
from impacttrace.logging_config import summarize_array
from impacttrace.profiles.service import ProfileService
from impacttrace.profiles.templates import get_template, list_templates
from impacttrace.schemas.collision import CollisionInputRequest
from impacttrace.schemas.common import MethodLabel
from impacttrace.schemas.simulation import JobState, SPHRunRequest
from impacttrace.sph.resolution import plan_simulation_resources


def test_documented_solar_system_templates_and_epistemic_separation():
    templates = list_templates()
    ids = {t.template_id for t in templates}
    for required in ("earth", "theia", "mercury", "moon", "mars", "venus"):
        assert required in ids
        tpl = get_template(required)
        assert tpl is not None
        assert len(tpl.observed_properties) >= 1
        assert len(tpl.modelled_assumptions) >= 1

    # Backward-compatible aliases must still resolve cleanly
    assert get_template("earth_like") is not None
    assert get_template("mars_embryo") is not None


def test_auto_resolution_planner_scales_with_fidelity():
    svc = ProfileService()
    earth = svc.create_from_template("earth")
    theia = svc.create_from_template("theia")
    cfg = build_collision_configuration(
        CollisionInputRequest(speed_value=1.15, speed_unit="v_esc_mut", impact_angle_deg=45.0),
        target=earth,
        impactor=theia,
    )
    p_high = plan_simulation_resources(cfg, fidelity="high")
    p_higher = plan_simulation_resources(cfg, fidelity="higher")
    p_res = plan_simulation_resources(cfg, fidelity="research")

    assert p_high.total_particles < p_higher.total_particles < p_res.total_particles
    assert p_high.estimated_runtime_seconds > 0
    assert 30 <= p_high.expected_total_snapshots <= 36
    assert 60 <= p_higher.expected_total_snapshots <= 65
    assert p_res.expected_total_snapshots >= 90


def test_structured_array_summary_never_dumps_raw_arrays():
    arr = np.linspace(100.0, 5000.0, 10000)
    summary = summarize_array("test_densities", arr, unit="kg/m^3")
    assert summary["shape"] == [10000]
    assert summary["invalid_count"] == 0
    assert summary["min"] == 100.0
    assert summary["max"] == 5000.0
    assert "sample" not in summary


def test_real_numba_planetary_sph_end_to_end_job():
    """Verify real hydrodynamic + gravitational particle evolution, snapshots, energy conservation, and timeline."""
    mgr = SimulationJobManager(max_workers=1)
    job = mgr.submit_sph_job(
        SPHRunRequest(
            experiment_title="Earth + Theia High Real SPH",
            target_template_id="earth",
            impactor_template_id="theia",
            speed_v_esc=1.15,
            impact_angle_deg=45.0,
            fidelity="high",
            n_particles_target=500,
            duration_seconds=7200.0,
            n_snapshots=30,
            mode="auto_sph",
        )
    )

    for _ in range(160):
        cur = mgr.get_job(job.job_id)
        if cur and cur.state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED):
            break
        time.sleep(0.25)

    final_job = mgr.get_job(job.job_id)
    assert final_job is not None
    assert final_job.state == JobState.SUCCEEDED, f"Job failed: {final_job.error_message}"
    assert final_job.output_manifest is not None
    assert final_job.output_manifest.solver_executed is True
    assert final_job.output_manifest.steps_completed > 50
    assert len(final_job.output_manifest.snapshot_paths) >= 6

    # Physical conservation checks across real shock collision
    assert final_job.output_manifest.relative_energy_drift is not None
    assert final_job.output_manifest.relative_energy_drift < 0.08
    assert final_job.output_manifest.relative_angular_momentum_drift is not None
    assert final_job.output_manifest.relative_angular_momentum_drift < 1e-4

    # Emergent post-impact result & multi-frame 3D timeline
    assert final_job.result_id is not None
    res = mgr.get_result(final_job.result_id)
    assert res is not None
    assert res.method == MethodLabel.SPH_POSTPROCESSED
    assert len(res.remnants) >= 1

    timeline = mgr.get_timeline(job.job_id)
    assert timeline is not None
    assert timeline["frame_count"] >= 6
    assert timeline["frames"][-1]["time_s"] > 0.0
