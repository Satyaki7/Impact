"""Tests for Components 5 (SWIFT SPH Adapter), 6 (Job Manager), 7 (Post-Processing), and 9 (Viz)."""

from __future__ import annotations

import time
from pathlib import Path

from impacttrace.collision.engine import build_collision_configuration
from impacttrace.jobs.manager import SimulationJobManager
from impacttrace.normalization.normalizer import normalize_prediction_result
from impacttrace.postprocess.processor import process_sph_snapshot
from impacttrace.prediction.engine import prediction_engine
from impacttrace.profiles.service import ProfileService
from impacttrace.schemas.collision import CollisionInputRequest
from impacttrace.schemas.common import MethodLabel
from impacttrace.schemas.simulation import JobState, SPHRunRequest, SnapshotProcessRequest
from impacttrace.sph.swift_adapter import SwiftPlanetaryAdapter
from impacttrace.visualization.engine import (
    build_collision_visualization,
    build_planet_visualization,
)


def test_swift_ic_bundle_and_postprocess_pipeline(tmp_path: Path):
    svc = ProfileService()
    earth = svc.create_from_template("earth_like")
    mars = svc.create_from_template("mars_embryo")
    cfg = build_collision_configuration(
        CollisionInputRequest(speed_value=1.15, speed_unit="v_esc_mut", impact_angle_deg=45.0),
        target=earth,
        impactor=mars,
    )

    adapter = SwiftPlanetaryAdapter()
    req = SPHRunRequest(n_particles_target=300, mode="prepare_bundle_only")
    bundle = adapter.prepare(cfg, req, tmp_path)

    assert bundle.ic_validation_passed is True
    assert Path(bundle.ic_hdf5_path).exists()
    assert Path(bundle.config_yaml_path).exists()
    assert bundle.total_particles > 300

    # Post-process the generated HDF5 snapshot with iterative gravitational binding
    norm_res, preview = process_sph_snapshot(
        SnapshotProcessRequest(snapshot_path=bundle.ic_hdf5_path, min_remnant_particles=15),
        initial_mass_kg=bundle.total_mass_kg,
    )
    assert norm_res.method == MethodLabel.SPH_POSTPROCESSED
    assert len(norm_res.remnants) >= 1
    assert norm_res.diagnostics["mass_conservation"].status == "computed"
    assert norm_res.diagnostics["linear_momentum"].status == "computed"
    assert preview["displayed_particles"] > 0

    # Visualization payload MUST clearly label actual SPH vs. ML schematic
    viz_sph = build_collision_visualization(cfg, norm_res, sph_particles=preview)
    assert viz_sph.render_mode == "sph_actual"
    assert viz_sph.is_actual_simulation is True

    raw_ml = prediction_engine.predict(cfg, preferred_model_id="dou_datasetL_v1")
    norm_ml = normalize_prediction_result(cfg, raw_ml)
    viz_ml = build_collision_visualization(cfg, norm_ml)
    assert viz_ml.render_mode == "ml_schematic"
    assert viz_ml.is_actual_simulation is False

    planet_viz = build_planet_visualization(earth)
    assert len(planet_viz.layers) == 2


def test_async_job_manager_lifecycle():
    mgr = SimulationJobManager(max_workers=1)
    job = mgr.submit_sph_job(
        SPHRunRequest(
            target_mass_earth=1.0,
            impactor_mass_earth=0.15,
            n_particles_target=250,
            mode="prepare_bundle_only",
        )
    )
    # Wait up to 15s for background worker to finish IC prep + post-process
    for _ in range(60):
        cur = mgr.get_job(job.job_id)
        if cur and cur.state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED):
            break
        time.sleep(0.25)

    final_job = mgr.get_job(job.job_id)
    assert final_job is not None
    assert final_job.state == JobState.SUCCEEDED
    assert final_job.bundle is not None
    assert final_job.result_id is not None
    assert mgr.get_result(final_job.result_id) is not None
