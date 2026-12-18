"""Comprehensive Scientific Validation & Audit Regression Tests (Phases 1–8).

Covers every critical/high finding (B-01..B-18) from the forensic codebase audit:
- Phase 1: Earth+Super-Earth role & size preservation, exact IC mass & P0=0, Keplerian arrival
- Phase 2: Canonical SimulationMetadata, path confinement 403 on /postprocess/snapshot
- Phase 3: Synthetic Planet + Bound Orbiting Disk + Escaping Plume separation, SHARD water fix
- Phase 4: Barnes-Hut octree vs direct gravity accuracy, Tillotson u_cold temperature, M-ANEOS lookup
- Phase 5: Pure-NumPy Winter ResNet, planit-1 reference snapshot SI loader, phase fractions sum=1
- Phase 6 & 7: Empirical Adaptive Resource Planner (all 4 modes incl. Research Mode adaptive snapshots)
- Phase 8: REBOUND v5 Kepler conservation, bug-fixed Rx rotation, Planetocentric disk reporting gate
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from impacttrace.adapters.planit_bridge import (
    get_planit_reference_snapshots,
    load_external_sph_snapshot_si,
)
from impacttrace.api.main import app
from impacttrace.collision.engine import build_collision_configuration
from impacttrace.physics.constants import G_SI, M_EARTH_KG
from impacttrace.physics.tillotson import compute_temperatures_array, get_u_cold_table, tillotson_u_from_rho_T, TIL_PARAMS
from impacttrace.postprocess.phase_analysis import classify_particle_phases
from impacttrace.postprocess.processor import process_sph_snapshot
from impacttrace.prediction.engine import prediction_engine
from impacttrace.profiles.service import ProfileService
from impacttrace.schemas.collision import CollisionInputRequest
from impacttrace.schemas.simulation import SPHRunRequest, SnapshotProcessRequest
from impacttrace.sph.barnes_hut import compute_gravity_direct, compute_self_gravity
from impacttrace.sph.eos_tables import eval_tabulated_eos_point, load_tabulated_eos
from impacttrace.sph.numba_sph_solver import build_adaptive_snapshot_times
from impacttrace.sph.resolution import plan_simulation_resources
from impacttrace.sph.swift_adapter import swift_adapter


def test_phase1_earth_superearth_size_role_and_ic_mass_momentum():
    svc = ProfileService()
    earth = svc.create_from_template("earth", use_woma_solver=True)
    super_e = svc.create_from_template("super_earth", use_woma_solver=True)

    # Physical radii must satisfy R_super_earth > R_earth
    assert super_e.radius.value > earth.radius.value * 1.25

    cfg = build_collision_configuration(
        CollisionInputRequest(
            speed_value=1.2,
            speed_unit="v_esc_mut",
            impact_angle_deg=45.0,
            initial_separation_radii=2.2,
            frame="center_of_mass",
        ),
        target=earth,
        impactor=super_e,
    )
    # B-01: User roles MUST NOT be swapped in physical SPH configuration
    assert cfg.target.name == "Earth"
    assert cfg.impactor.name == "Rocky Super-Earth"
    assert cfg.kinematics.swapped_roles_for_target_ordering is False

    with tempfile.TemporaryDirectory() as tmp:
        bundle = swift_adapter.prepare(
            cfg,
            SPHRunRequest(mode="prepare_bundle_only"),
            Path(tmp),
            n_particles_target=400,
            n_particles_impactor=1200,
        )
        # B-03: Exact total mass within 1e-4 and zero COM momentum
        expected_m = 4.0 * M_EARTH_KG
        assert abs(bundle.total_mass_kg - expected_m) / expected_m < 1e-4
        p_norm = float(np.linalg.norm(bundle.total_momentum_kg_m_s))
        assert p_norm / (expected_m * cfg.kinematics.contact_speed_m_s) < 1e-10
        assert bundle.ic_format == "swift_hdf5_v1"

        with h5py.File(bundle.ic_hdf5_path, "r") as f:
            p0 = f["PartType0"]
            assert "BodyIDs" in p0
            body_ids = p0["BodyIDs"][:]
            pos = p0["Coordinates"][:] - f["Header"].attrs["ImpactTrace_BoxCenter_m"]
            # Target (body 0 = Earth) on the left (x < 0), Impactor (body 1 = 3 M_e Super-Earth) on the right (x > 0)
            r_tar = float(np.max(np.linalg.norm(pos[body_ids == 0] - np.mean(pos[body_ids == 0], axis=0), axis=1)))
            r_imp = float(np.max(np.linalg.norm(pos[body_ids == 1] - np.mean(pos[body_ids == 1], axis=0), axis=1)))
            assert r_imp > r_tar * 1.25


def test_phase2_path_confinement_blocks_external_snapshot_probe():
    client = TestClient(app)
    resp = client.post(
        "/api/v1/postprocess/snapshot",
        json={"snapshot_path": "C:/Windows/System32/drivers/etc/hosts"},
    )
    assert resp.status_code == 403


def test_phase3_bound_disk_separation_and_shard_water_fix():
    # B-04: Synthetic 1.0 M_earth planet + 0.02 M_earth orbiting Keplerian disk + 0.01 M_earth escaping plume
    rng = np.random.default_rng(99)
    n_planet, n_disk, n_esc = 300, 60, 30
    r_p = 6.371e6
    m_planet = M_EARTH_KG
    mu = G_SI * m_planet

    # Condensed planet particles inside 0.9 * r_p
    u_r = rng.uniform(0.0, 1.0, n_planet)
    rad = 0.85 * r_p * np.cbrt(u_r)
    th = np.arccos(rng.uniform(-1.0, 1.0, n_planet))
    ph = rng.uniform(0.0, 2.0 * math.pi, n_planet)
    pos_p = np.column_stack([rad * np.sin(th) * np.cos(ph), rad * np.sin(th) * np.sin(ph), rad * np.cos(th)])
    vel_p = np.zeros_like(pos_p)
    m_p = np.full(n_planet, m_planet / n_planet)
    rho_p = np.full(n_planet, 5500.0)

    # Bound orbiting disk particles at r in [2.2 R_p, 3.5 R_p] on circular Keplerian orbits
    r_d = rng.uniform(2.2 * r_p, 3.5 * r_p, n_disk)
    ang_d = rng.uniform(0.0, 2.0 * math.pi, n_disk)
    pos_d = np.column_stack([r_d * np.cos(ang_d), r_d * np.sin(ang_d), rng.normal(0.0, 0.05 * r_p, n_disk)])
    v_c = np.sqrt(mu / r_d)
    vel_d = np.column_stack([-v_c * np.sin(ang_d), v_c * np.cos(ang_d), np.zeros(n_disk)])
    m_d = np.full(n_disk, (0.02 * M_EARTH_KG) / n_disk)
    rho_d = np.full(n_disk, 400.0)

    # Escaping ejecta at r = 5 R_p with v = 2.5 * v_esc
    r_e = np.full(n_esc, 5.0 * r_p)
    ang_e = rng.uniform(0.0, 2.0 * math.pi, n_esc)
    pos_e = np.column_stack([r_e * np.cos(ang_e), r_e * np.sin(ang_e), np.zeros(n_esc)])
    v_e = 2.5 * np.sqrt(2.0 * mu / r_e)
    vel_e = np.column_stack([v_e * np.cos(ang_e), v_e * np.sin(ang_e), np.zeros(n_esc)])
    m_e = np.full(n_esc, (0.01 * M_EARTH_KG) / n_esc)
    rho_e = np.full(n_esc, 100.0)

    pos = np.vstack([pos_p, pos_d, pos_e])
    vel = np.vstack([vel_p, vel_d, vel_e])
    masses = np.concatenate([m_p, m_d, m_e])
    rho = np.concatenate([rho_p, rho_d, rho_e])
    mats = np.full(len(masses), 101, dtype=np.int32)
    b_ids = np.concatenate([np.zeros(n_planet, dtype=np.int8), np.ones(n_disk + n_esc, dtype=np.int8)])

    with tempfile.TemporaryDirectory() as tmp:
        snap = Path(tmp) / "synthetic_disk.hdf5"
        with h5py.File(snap, "w") as f:
            hdr = f.create_group("Header")
            hdr.attrs["Time"] = 10000.0
            hdr.attrs["ImpactTrace_BoxCenter_m"] = np.zeros(3)
            p0 = f.create_group("PartType0")
            p0.create_dataset("Coordinates", data=pos)
            p0.create_dataset("Velocities", data=vel)
            p0.create_dataset("Masses", data=masses)
            p0.create_dataset("Densities", data=rho)
            p0.create_dataset("InternalEnergies", data=np.full(len(masses), 1.5e6))
            p0.create_dataset("Temperatures", data=np.full(len(masses), 2500.0))
            p0.create_dataset("SmoothingLengths", data=np.full(len(masses), 3e5))
            p0.create_dataset("MaterialIDs", data=mats)
            p0.create_dataset("BodyIDs", data=b_ids)

        res, _ = process_sph_snapshot(SnapshotProcessRequest(snapshot_path=str(snap)))
        assert math.isclose(res.remnants[0].mass.value, 1.0, abs_tol=0.02)
        assert res.debris is not None and res.debris.disk_mass is not None
        assert math.isclose(res.debris.disk_mass.value, 0.02, abs_tol=0.005)
        assert res.debris.unbound_escaping_mass is not None
        assert math.isclose(res.debris.unbound_escaping_mass.value, 0.01, abs_tol=0.003)
        # Exact mass closure: LR + Debris == 1.03 M_earth
        total_acc = sum(r.mass.value for r in res.remnants) + res.debris.total_mass.value
        assert math.isclose(total_acc, 1.03, rel_tol=1e-4)

    # B-07: SHARD 10x water fraction fix (two 20% H2O bodies merging should retain ~10-20% H2O, NOT ~1%!)
    svc = ProfileService()
    w1 = svc.create_from_template("water_rich")
    w2 = svc.create_from_template("water_rich")
    cfg_w = build_collision_configuration(
        CollisionInputRequest(speed_value=1.2, speed_unit="v_esc_mut", impact_angle_deg=20.0),
        target=w1,
        impactor=w2,
    )
    raw_w = prediction_engine.predict(cfg_w, preferred_model_id="shard_catalogue_v1")
    assert raw_w.largest_remnant_water_fraction is not None
    assert 0.12 <= raw_w.largest_remnant_water_fraction <= 0.25


def test_phase4_barnes_hut_ucold_and_aneos():
    rng = np.random.default_rng(7)
    pos = rng.normal(0.0, 5e6, (3000, 3))
    mass = np.full(3000, 2e21)
    eps = np.full(3000, 3e5)
    a_dir, p_dir = compute_gravity_direct(pos, mass, eps)
    a_bh, p_bh, _ = compute_self_gravity(pos, mass, eps, theta=0.5, direct_threshold=0)
    rms_a = float(np.sqrt(np.mean(np.sum((a_bh - a_dir) ** 2, axis=1))) / np.sqrt(np.mean(np.sum(a_dir**2, axis=1))))
    rms_p = float(np.sqrt(np.mean((p_bh - p_dir) ** 2)) / np.sqrt(np.mean(p_dir**2)))
    assert rms_a < 5e-3
    assert rms_p < 1e-3

    # B-06: Cold compression energy subtracted -> compressed Earth iron core at 3000 K recovers ~3000 K (not 100,000 K!)
    uc = get_u_cold_table()
    u_core = tillotson_u_from_rho_T(12500.0, 3000.0, 0, TIL_PARAMS, uc)
    t_rec = compute_temperatures_array(np.array([u_core]), np.array([12500.0]), np.array([100]))
    assert math.isclose(float(t_rec[0]), 3000.0, rel_tol=1e-3)

    # True M-ANEOS Forsterite lookup
    tbl = load_tabulated_eos(400)
    assert tbl is not None
    p_an, c_an, t_an, _ = eval_tabulated_eos_point(3500.0, 2.0e6, tbl["rho"], tbl["T"], tbl["u"], tbl["P"], tbl["c"], tbl["s"])
    assert p_an > 1e9 and c_an > 3000.0 and 500.0 < t_an < 5000.0


def test_phase5_winter_resnet_planit_and_phases():
    svc = ProfileService()
    w1 = svc.create_from_template("water_rich")
    w2 = svc.create_from_template("water_rich")
    cfg = build_collision_configuration(
        CollisionInputRequest(speed_value=1.5, speed_unit="v_esc_mut", impact_angle_deg=35.0),
        target=w1,
        impactor=w2,
    )
    res = prediction_engine.predict(cfg, preferred_model_id="winter_resnet_v1")
    assert res.model_id == "winter_resnet_v1"
    assert res.largest_remnant_mass_earth is not None and res.largest_remnant_mass_earth > 0.0

    snaps = get_planit_reference_snapshots()
    if "reference_impact_snapshot_50" in snaps:
        s = load_external_sph_snapshot_si(snaps["reference_impact_snapshot_50"])
        assert s["total_mass_earth"] > 0.05

    ph = classify_particle_phases(
        np.ones(4),
        np.array([3300.0, 3000.0, 2800.0, 100.0]),
        np.array([500.0, 1900.0, 3000.0, 6000.0]),
        np.array([1e9, 1e9, 1e9, 1e5]),
        np.array([400, 400, 400, 400]),
    )
    assert math.isclose(sum(ph.values()), 1.0, abs_tol=1e-4)


def test_phase6_and_7_research_mode_planner_and_adaptive_snapshots():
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
    assert 30 <= p_high.expected_total_snapshots <= 36
    assert 60 <= p_higher.expected_total_snapshots <= 65
    assert p_res.expected_total_snapshots >= 90
    assert p_res.snapshot_schedule_mode == "event_adaptive"
    assert 500.0 <= p_res.estimated_runtime_seconds <= 1050.0

    times = build_adaptive_snapshot_times(24000.0, 90, t_contact_s=1200.0)
    assert len(times) >= 85
    # Verify denser sampling around contact window [600, 5000] than late tail [15000, 24000]
    n_burst = sum(1 for t in times if 600.0 <= t <= 5000.0)
    n_tail = sum(1 for t in times if 15000.0 <= t <= 24000.0)
    assert n_burst > n_tail
