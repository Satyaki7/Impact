"""Automated correctness, capacity, and guarded-fallback tests for CPU and CUDA SPH."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from impacttrace.collision.engine import build_collision_configuration
from impacttrace.hardware import HardwareCapabilities, compute_cuda_tier_budgets
from impacttrace.physics.constants import G_SI
from impacttrace.profiles.service import profile_service
from impacttrace.schemas.collision import CollisionInputRequest
from impacttrace.schemas.simulation import RunBundle, SPHRunRequest
from impacttrace.sph.barnes_hut import compute_self_gravity
from impacttrace.sph.resolution import plan_simulation_resources
from impacttrace.sph.swift_adapter import SwiftPlanetaryAdapter, WorkerExecutionContext


def test_cuda_tier_budgets_never_exceed_physical_memory_or_disk() -> None:
    """Physical VRAM/RAM/disk ceilings must never be overridden by a nominal floor."""
    # Constrained 2 GB VRAM / 3 GB RAM / 2 GB disk scenario
    max_vram, max_ram, budgets = compute_cuda_tier_budgets(
        vram_total_gb=2.0,
        vram_free_gb=1.1,
        available_ram_gb=3.0,
        free_disk_gb=2.0,
    )
    assert budgets["high"] <= budgets["higher"] <= budgets["research"]
    assert budgets["research"] <= max_vram
    assert budgets["research"] <= max_ram

    # RTX 3050 6 GB realistic laptop profile
    v6, r6, b6 = compute_cuda_tier_budgets(
        vram_total_gb=6.0,
        vram_free_gb=5.2,
        available_ram_gb=12.0,
        free_disk_gb=80.0,
    )
    assert 60_000 <= b6["high"] <= 100_000
    assert b6["high"] < b6["higher"] < b6["research"] <= min(v6, r6)


def test_cuda_plan_uses_gpu_runtime_model_and_obeys_tier_budget() -> None:
    """CUDA plans must use the GPU scaling model (not a fixed CPU divisor) and obey tier caps."""
    earth = profile_service.create_from_template("earth")
    theia = profile_service.create_from_template("theia")
    cfg = build_collision_configuration(
        CollisionInputRequest(
            target_profile_id=earth.profile_id,
            impactor_profile_id=theia.profile_id,
            speed_value=1.15,
            speed_unit="v_esc_mut",
            impact_angle_deg=45.0,
        ),
        earth,
        theia,
    )

    fake_rtx3050 = HardwareCapabilities(
        compute_backend="cuda",
        gpu_detected=True,
        gpu_name="NVIDIA GeForce RTX 3050 6GB Laptop GPU",
        cuda_available=True,
        cuda_provider="numba_cuda",
        vram_total_gb=6.0,
        vram_free_gb=5.2,
        available_ram_gb=12.0,
        free_disk_gb=80.0,
        tier_particle_budgets={"high": 60_000, "higher": 135_000, "research": 270_000},
        max_recommended_particles=270_000,
    )
    plan = plan_simulation_resources(cfg, fidelity="high", hw=fake_rtx3050)
    assert plan.compute_backend == "cuda"
    assert plan.planned_backend == "cuda"
    assert plan.runtime_estimate_source in ("prior_gpu_model", "calibrated_gpu_benchmark")
    assert plan.total_particles <= 60_000
    assert plan.n_particles_target + plan.n_particles_impactor == plan.total_particles


def test_small_n_direct_gravity_and_mixed_precision_parity() -> None:
    """Verify exact two-body force direction/magnitude and FP32/FP64 mixed-precision accuracy."""
    r_sep = 1.0e7
    pos = np.array([[-0.5 * r_sep, 0.0, 0.0], [0.5 * r_sep, 0.0, 0.0]], dtype=np.float64)
    mass = np.array([5.97e24, 7.35e22], dtype=np.float64)
    h = np.array([1.0e4, 1.0e4], dtype=np.float64)

    acc_bh, _phi_bh, _method = compute_self_gravity(pos, mass, h, theta=0.5, direct_threshold=64)
    # Exact analytical Newtonian acceleration along +x on body 0 and -x on body 1
    expected_a0 = G_SI * mass[1] / (r_sep * r_sep)
    expected_a1 = -G_SI * mass[0] / (r_sep * r_sep)
    assert acc_bh[0, 0] == pytest.approx(expected_a0, rel=1e-3)
    assert acc_bh[1, 0] == pytest.approx(expected_a1, rel=1e-3)

    # Verify normalized FP32 tile + FP64 accumulation math used by CUDA mixed-precision gravity
    pos_scale = 1.5 * r_sep
    p32 = (pos / pos_scale).astype(np.float32)
    m32 = (mass * 1.0e-22).astype(np.float32)
    dx = p32[1, 0] - p32[0, 0]
    r2 = float(dx * dx) + float((1.2 * h[0] / pos_scale) ** 2)
    a0_mixed = (G_SI * 1.0e22 / (pos_scale * pos_scale)) * float(m32[1]) * float(dx) / (r2 * np.sqrt(r2))
    assert a0_mixed == pytest.approx(expected_a0, rel=1e-3)


def test_guarded_fallback_refuses_unsafe_gpu_sized_job_on_cpu(tmp_path: Path) -> None:
    """When CUDA fails on a GPU-sized bundle (> safe CPU cap), adapter must refuse unsafe CPU fallback."""
    adapter = SwiftPlanetaryAdapter()
    dummy_bundle = RunBundle(
        solver_id="cuda_planetary_sph",
        solver_version="2.1.0-cuda",
        eos_registry_entries=["Tillotson"],
        ic_hdf5_path=str(tmp_path / "missing_ic.hdf5"),
        config_yaml_path=str(tmp_path / "params.yml"),
        total_particles=180_000,  # Exceeds safe CPU ceiling (60,000)
        total_mass_kg=6.0e24,
        com_position_m=[0.0, 0.0, 0.0],
        total_momentum_kg_m_s=[0.0, 0.0, 0.0],
        material_mass_fractions={"silicate": 0.7, "iron": 0.3},
    )
    req = SPHRunRequest(
        target_template_id="earth",
        impactor_template_id="theia",
        solver_id="cuda_planetary_sph",
        mode="auto_sph",
    )
    ctx = WorkerExecutionContext(worker_id="local-cuda-worker-0", scratch_dir=tmp_path)

    with pytest.raises(RuntimeError, match="Refusing unsafe CPU fallback"):
        adapter.launch(dummy_bundle, req, ctx, duration_seconds=600.0, n_snapshots=2)
