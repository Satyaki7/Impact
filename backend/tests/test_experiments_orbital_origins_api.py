"""Tests for Saved Experiments, Impact Atlas, and FastAPI v1 API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from impacttrace.api.main import create_app
from impacttrace.experiments.service import ExperimentService
from impacttrace.profiles.service import ProfileService
from impacttrace.schemas.collision import CollisionInputRequest
from impacttrace.schemas.experiment import ExperimentCreateRequest


def test_experiment_persistence_and_comparison(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'test_exp.db').as_posix()}"
    exp_svc = ExperimentService(db_url=db_url)
    p_svc = ProfileService()
    earth = p_svc.create_from_template("earth_like")
    mars = p_svc.create_from_template("mars_embryo")

    e1 = exp_svc.create_and_run_experiment(
        ExperimentCreateRequest(
            title="Low-speed oblique",
            collision_input=CollisionInputRequest(
                target_profile=earth,
                impactor_profile=mars,
                speed_value=1.15,
                impact_angle_deg=45.0,
            ),
        )
    )
    e2 = exp_svc.create_and_run_experiment(
        ExperimentCreateRequest(
            title="High-speed erosion",
            collision_input=CollisionInputRequest(
                target_profile=earth,
                impactor_profile=mars,
                speed_value=4.5,
                impact_angle_deg=20.0,
            ),
            parent_experiment_id=e1.experiment_id,
        )
    )
    loaded = exp_svc.get_experiment(e1.experiment_id)
    assert loaded is not None and loaded.config_hash == e1.config_hash

    comp = exp_svc.compare_experiments([e1.experiment_id, e2.experiment_id])
    assert len(comp.aligned_metrics) == 2


def test_fastapi_end_to_end_endpoints():
    client = TestClient(create_app())
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["components"] == 12

    r_tpl = client.post("/api/v1/templates/earth_like/instantiate")
    assert r_tpl.status_code == 200
    p1_id = r_tpl.json()["profile"]["profile_id"]

    r_tpl2 = client.post("/api/v1/templates/mars_embryo/instantiate")
    p2_id = r_tpl2.json()["profile"]["profile_id"]

    r_pred = client.post(
        "/api/v1/predictions",
        json={
            "target_profile_id": p1_id,
            "impactor_profile_id": p2_id,
            "speed_value": 1.2,
            "speed_unit": "v_esc_mut",
            "impact_angle_deg": 45.0,
        },
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["visualization"]["render_mode"] == "ml_schematic"
    assert body["result"]["diagnostics"]["energy_conservation"]["status"] == "unavailable"

    assert client.get("/api/v1/origins-library/cases").status_code == 200
    assert client.get("/api/v1/experiments").status_code == 200
