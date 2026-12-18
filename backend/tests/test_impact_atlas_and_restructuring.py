"""Regression tests for Impact Atlas (35-case catalogue), High/Higher/Research fidelity
migration, retired Orbital/Origins routes, and preserved Saved Experiments."""

from __future__ import annotations

from fastapi.testclient import TestClient

from impacttrace.api.main import app
from impacttrace.atlas.service import impact_atlas_service
from impacttrace.collision.engine import build_collision_configuration
from impacttrace.profiles.service import profile_service
from impacttrace.schemas.collision import CollisionInputRequest
from impacttrace.schemas.simulation import SPHRunRequest
from impacttrace.sph.resolution import (
    FIDELITY_SNAPSHOT_BANDS,
    SimulationPlan,
    plan_simulation_resources,
)

client = TestClient(app)


def test_impact_atlas_loads_all_35_validated_cases():
    resp = client.get("/api/v1/origins-library/cases")
    assert resp.status_code == 200
    data = resp.json()
    assert data["catalogue_name"] == "Impact Atlas"
    assert data["subtitle"] == "Documented planetary collision cases"
    assert data["total_cases"] == 35
    assert data["filtered_count"] == 35
    assert len(data["cases"]) == 35

    ids = [c["case_id"] for c in data["cases"]]
    for i in range(1, 36):
        assert f"CASE-{i:02d}" in ids

    # Every case has independent dimensions & citations, and none claims faithful reproduction
    for cid in ids:
        rec = impact_atlas_service.get_case(cid)
        assert rec is not None
        assert rec.assessment.evidence_category in {"A", "B", "C", "D", "E"}
        assert rec.assessment.docx_feasibility_level in {"L1", "L2", "L3", "L4"}
        assert len(rec.published_science.citations) >= 1
        assert rec.impacttrace_simulation.disposition in {
            "display_only",
            "illustrative",
            "approximate_reconstruction",
        }


def test_impact_atlas_filtering_and_2026_verification_flags():
    # Filter launchable-only
    r_launch = client.get("/api/v1/origins-library/cases?launchable_only=true")
    assert r_launch.status_code == 200
    launch_cases = r_launch.json()["cases"]
    launch_ids = {c["case_id"] for c in launch_cases}
    assert launch_ids == {"CASE-03", "CASE-07", "CASE-12", "CASE-20", "CASE-21", "CASE-23"}
    for c in launch_cases:
        assert c["target_name"]
        assert c["impactor_name"]
        assert len(c["concise_story"]) > 40

    # Filter by search + evidence category
    r_search = client.get("/api/v1/origins-library/cases?search=Uranus&evidence_category=B")
    assert r_search.status_code == 200
    assert any(c["case_id"] == "CASE-01" for c in r_search.json()["cases"])

    # Verify 2026 source claims are explicitly flagged (never silently presented as verified)
    r_dart = client.get("/api/v1/origins-library/cases/CASE-34")
    assert r_dart.status_code == 200
    dart = r_dart.json()
    assert dart["published_science"]["has_unverified_2026_claims"] is True
    assert dart["published_science"]["editorial_verification_note"] is not None


def test_impact_atlas_capability_gate():
    # Eligible case succeeds with explicit assumptions & disclaimer
    r_ok = client.get("/api/v1/origins-library/cases/CASE-07/launch-config")
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["case_id"] == "CASE-07"
    assert body["recipe"]["default_fidelity"] == "high"
    assert len(body["recipe"]["explicit_assumptions"]) >= 2
    assert "approximate reconstruction" in body["recipe"]["reconstruction_disclaimer"].lower()

    # Display-only / incomplete cases are strictly blocked from launching
    for blocked_id in ["CASE-04", "CASE-29", "CASE-34"]:
        r_blk = client.get(f"/api/v1/origins-library/cases/{blocked_id}/launch-config")
        assert r_blk.status_code == 422


def test_fidelity_contract_high_higher_research_and_legacy_tolerance():
    # Default fidelity is high
    req = SPHRunRequest()
    assert req.fidelity == "high"

    # API rejects legacy 'quick' and 'standard' on new requests
    for bad_fid in ["quick", "standard"]:
        r = client.post(
            "/api/v1/simulation-jobs/plan",
            json={
                "target_template_id": "earth",
                "impactor_template_id": "theia",
                "speed_v_esc": 1.15,
                "impact_angle_deg": 45.0,
                "fidelity": bad_fid,
            },
        )
        assert r.status_code == 422

    # Planner snapshot counts strictly obey promised bands (30-36, 60-65, >=90 incl. t=0)
    earth = profile_service.create_from_template("earth")
    theia = profile_service.create_from_template("theia")
    cfg = build_collision_configuration(
        CollisionInputRequest(
            target_profile=earth,
            impactor_profile=theia,
            speed_value=1.15,
            speed_unit="v_esc_mut",
            impact_angle_deg=45.0,
        ),
        target=earth,
        impactor=theia,
    )

    for fid, (b_min, b_max) in FIDELITY_SNAPSHOT_BANDS.items():
        plan = plan_simulation_resources(cfg, fidelity=fid)  # type: ignore[arg-type]
        assert plan.expected_total_snapshots == plan.n_snapshots + 1
        assert plan.expected_total_snapshots >= b_min
        if b_max is not None:
            assert plan.expected_total_snapshots <= b_max

    # Request override violating minimum band is rejected
    r_low = client.post(
        "/api/v1/simulation-jobs/plan",
        json={
            "target_template_id": "earth",
            "impactor_template_id": "theia",
            "fidelity": "higher",
            "n_snapshots": 20,
        },
    )
    assert r_low.status_code in (400, 422)

    # Legacy persisted SimulationPlan rows with fidelity='quick' or 'standard' still deserialize
    legacy_plan = SimulationPlan(
        fidelity="quick",
        solver_id="numba_planetary_sph",
        solver_label="Legacy",
        cpu_logical_threads=8,
        available_ram_gb=8.0,
        n_particles_target=1500,
        n_particles_impactor=500,
        total_particles=2000,
        initial_separation_radii=2.2,
        duration_seconds=5400.0,
        duration_hours=1.5,
        n_snapshots=18,
        estimated_runtime_seconds=30.0,
        estimated_storage_mb=2.0,
        estimated_ram_mb=100.0,
        resolution_rationale="Legacy persisted row",
    )
    assert legacy_plan.fidelity == "quick"


def test_retired_orbital_origins_and_preset_routes_return_404():
    assert client.post("/api/v1/orbital/evolve", json={}).status_code == 404
    assert client.post("/api/v1/orbital/chain", json={}).status_code == 404
    assert client.post("/api/v1/orbital/protolunar-disk", json={}).status_code == 404
    assert client.get("/api/v1/origins/bodies").status_code == 404
    # /experiments/presets is retired (falls through to UUID path param validation -> 422)
    assert client.get("/api/v1/experiments/presets").status_code in (404, 422)

    # Saved experiments history endpoint remains intact
    assert client.get("/api/v1/experiments").status_code == 200


def test_startup_hardware_probe_and_rtx3050_cuda_scaling():
    from impacttrace.hardware import HardwareCapabilities, compute_cuda_tier_budgets

    # Live startup hardware endpoint works cleanly
    r_hw = client.get("/api/v1/system/hardware")
    assert r_hw.status_code == 200
    hw_json = r_hw.json()
    assert hw_json["compute_backend"] in ("cpu", "cuda")
    assert hw_json["cpu_logical_threads"] >= 1

    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["compute_backend"] == hw_json["compute_backend"]

    # Verify RTX 3050 8 GB Desktop scales cleanly up to 1,000,000 particles in Research Mode
    _, _, budgets_8gb = compute_cuda_tier_budgets(
        vram_total_gb=8.0, vram_free_gb=7.4, available_ram_gb=16.0, free_disk_gb=80.0
    )
    assert budgets_8gb["high"] == 120_000
    assert budgets_8gb["higher"] == 350_000
    assert budgets_8gb["research"] == 1_000_000

    # Verify RTX 3050 4 GB Laptop scales safely without VRAM OOM
    _, _, budgets_4gb = compute_cuda_tier_budgets(
        vram_total_gb=4.0, vram_free_gb=3.5, available_ram_gb=12.0, free_disk_gb=50.0
    )
    assert 50_000 <= budgets_4gb["high"] <= 70_000
    assert 150_000 <= budgets_4gb["higher"] <= 200_000
    assert 400_000 <= budgets_4gb["research"] <= 600_000

    # Verify planner switches to cuda_planetary_sph when CUDA HardwareCapabilities is active
    sim_hw = HardwareCapabilities(
        compute_backend="cuda",
        cpu_logical_threads=12,
        cpu_physical_cores=6,
        total_ram_gb=16.0,
        available_ram_gb=12.0,
        free_disk_gb=80.0,
        gpu_detected=True,
        gpu_name="NVIDIA GeForce RTX 3050",
        cuda_available=True,
        cuda_provider="numba_cuda",
        vram_total_gb=8.0,
        vram_free_gb=7.4,
        max_recommended_particles=1_000_000,
        tier_particle_budgets=budgets_8gb,
    )
    earth = profile_service.create_from_template("earth")
    theia = profile_service.create_from_template("theia")
    cfg = build_collision_configuration(
        CollisionInputRequest(
            target_profile=earth,
            impactor_profile=theia,
            speed_value=1.15,
            speed_unit="v_esc_mut",
            impact_angle_deg=45.0,
        ),
        target=earth,
        impactor=theia,
    )
    p_res = plan_simulation_resources(cfg, fidelity="research", hw=sim_hw)
    assert p_res.compute_backend == "cuda"
    assert p_res.solver_id == "cuda_planetary_sph"
    assert 40_000 <= p_res.total_particles <= 1_000_000
    assert p_res.estimated_runtime_seconds <= 600.0
    assert p_res.expected_total_snapshots >= 90
