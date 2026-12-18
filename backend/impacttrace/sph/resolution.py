"""Empirically Calibrated Adaptive Particle Resource Planner (Component 5/6).

Selects particle counts, physical duration, and snapshot schedules dynamically from:
- Real Solver v2 empirical hardware benchmarks (`data/hardware_benchmark.json`)
- Composite complexity fit t_step(N) = c1*N + c2*N*log2(N) + c3*N^2
- CFL step-count coupling N_steps(N) ~ T_dur * N^(1/3) * (c_s + v_c) / R_sum
- OS thread and RAM headroom reservations (>= 2 GB free RAM, <= 25% free disk)
- Minimum physical resolution check (detects infeasible high-mass-ratio requests)

Supports 3 user-facing fidelity modes (output cadence & resource policies):
- `high`: default/normal balance, 30-36 total HDF5 snapshots (default 34 incl. t=0), ~2.5-3.5 min local CPU
- `higher`: enhanced temporal detail, 60-65 total HDF5 snapshots (default 62 incl. t=0), ~5-7 min local CPU
- `research`: research-oriented temporal sampling, >=90 total HDF5 snapshots (default 91 incl. t=0), ~10-15 min local CPU
"""

from __future__ import annotations

import math
import os
import shutil
from typing import Literal

from pydantic import BaseModel, Field

from impacttrace.config import settings
from impacttrace.hardware import HardwareCapabilities, get_hardware_capabilities
from impacttrace.schemas.collision import CollisionConfiguration
from impacttrace.sph.benchmark import (
    HardwareBenchmarkProfile,
    load_benchmark_profile,
    predict_step_ms,
)


FidelityPreset = Literal["high", "higher", "research"]
LegacyFidelityPreset = Literal["high", "higher", "research", "quick", "standard"]

# Promised total snapshot bands (including t=0 snapshot_0000.hdf5)
FIDELITY_SNAPSHOT_BANDS: dict[str, tuple[int, int | None]] = {
    "high": (30, 36),
    "higher": (60, 65),
    "research": (90, None),
}


class SimulationPlan(BaseModel):
    fidelity: LegacyFidelityPreset
    fidelity_policy_version: str = "2.0.0"
    compute_backend: Literal["cuda", "cpu"] = "cpu"
    requested_backend: Literal["auto", "cuda", "cpu"] = "auto"
    planned_backend: Literal["cuda", "cpu", "swift"] = "cpu"
    runtime_estimate_source: Literal[
        "calibrated_gpu_benchmark",
        "prior_gpu_model",
        "calibrated_cpu_benchmark",
        "prior_cpu_model",
    ] = "prior_cpu_model"
    gpu_name: str | None = None
    vram_total_gb: float = 0.0
    estimated_vram_mb: float = 0.0
    solver_id: str
    solver_label: str
    cpu_logical_threads: int
    available_ram_gb: float
    free_disk_gb: float = 20.0
    n_particles_target: int
    n_particles_impactor: int
    total_particles: int
    predicted_actual_particles: int = 0
    initial_separation_radii: float
    duration_seconds: float
    duration_hours: float
    n_snapshots: int
    expected_total_snapshots: int = 0
    snapshot_band_min: int = 30
    snapshot_band_max: int | None = 36
    snapshot_schedule_mode: Literal["uniform", "event_adaptive"] = "uniform"
    estimated_steps: int = 1400
    estimated_runtime_seconds: float
    estimated_runtime_low_s: float = 0.0
    estimated_runtime_high_s: float = 0.0
    estimated_storage_mb: float
    estimated_ram_mb: float
    is_empirically_calibrated: bool = False
    feasibility_status: Literal["feasible", "limited_resolution", "infeasible"] = "feasible"
    infeasibility_reason: str | None = None
    resolution_rationale: str
    tradeoff_notes: list[str] = Field(default_factory=list)


def _detect_hardware() -> tuple[int, float, float]:
    """Probe local CPU thread count, available RAM (GB), and free disk space (GB).

    Returns:
        Tuple `(logical_threads, available_ram_gb, free_disk_gb)`.
    """
    threads = os.cpu_count() or 4
    avail_gb = 4.0
    free_disk_gb = 20.0
    try:
        import psutil  # type: ignore

        avail_gb = round(psutil.virtual_memory().available / (1024**3), 2)
    except Exception:
        pass
    try:
        usage = shutil.disk_usage(settings.data_dir if settings.data_dir.exists() else settings.project_root)
        free_disk_gb = round(usage.free / (1024**3), 2)
    except Exception:
        pass
    return threads, avail_gb, free_disk_gb


def _default_v2_benchmark(threads: int) -> HardwareBenchmarkProfile:
    """Conservative default Solver v2 scaling prior before `impacttrace benchmark` is run."""
    scale = 12.0 / max(threads, 2)
    return HardwareBenchmarkProfile(
        cpu_logical_threads=threads,
        numba_threads=threads,
        total_ram_gb=16.0,
        calibrated_at="prior-uncalibrated",
        c1_linear=0.0012 * scale,
        c2_nlogn=0.00055 * scale,
        c3_quad=0.0,
        fit_rel_uncertainty=0.25,
        hdf5_ms_per_1k_particles=10.0,
        ram_mb_per_1k_particles=1.8,
        seagen_packing_factor=1.12,
    )


def _default_gpu_benchmark(vram_total_gb: float) -> HardwareBenchmarkProfile:
    """Prior mixed-precision CUDA GPU step-time scaling model (before `impacttrace benchmark --backend cuda`).

    Models GPU-resident KDK + spatial-hash hydro O(N) + mixed-precision FP32 tiled self-gravity O(N^2)
    calibrated to Ampere RTX 3050 class hardware (~8 TFLOPS FP32, ~192 GB/s VRAM bandwidth).
    """
    # Scale throughput gently with GPU class (4 GB laptop ~0.75x, 6 GB ~0.95x, 8+ GB ~1.15x)
    perf_scale = 8.0 / max(4.0, min(16.0, vram_total_gb if vram_total_gb > 0 else 6.0))
    return HardwareBenchmarkProfile(
        solver_version="ImpactTrace-CUDA-SPH-v2.1",
        cpu_logical_threads=1,
        numba_threads=1,
        total_ram_gb=16.0,
        calibrated_at="prior-gpu-uncalibrated",
        # Hydro + KDK O(N) ~ 0.00018 ms/particle; mixed-precision FP32 tiled gravity O(N^2) ~ 4.5e-9 ms/pair
        c1_linear=0.00018 * perf_scale,
        c2_nlogn=0.0,
        c3_quad=4.5e-9 * perf_scale,
        fit_rel_uncertainty=0.30,
        hdf5_ms_per_1k_particles=10.0,
        ram_mb_per_1k_particles=1.8,
        seagen_packing_factor=1.12,
    )


def _estimate_steps_for_n(
    n_actual: int, duration_s: float, sum_radii_m: float, contact_speed_m_s: float
) -> int:
    """Estimate adaptive CFL step count accounting for h ~ N^(-1/3) scaling."""
    # Characteristic particle spacing h ~ 1.25 * R_sum / (N^(1/3))
    h_est = 1.25 * (0.5 * sum_radii_m) / max(n_actual ** (1.0 / 3.0), 5.0)
    v_sig_est = max(14000.0, 2.0 * 7500.0 + 0.8 * contact_speed_m_s)
    # Account for shock-heated CFL sound-speed spike (~1.4x more steps than ambient)
    dt_eff = max(1.5, min(25.0, 0.25 * h_est / v_sig_est * 2.2))
    return max(300, int(round(duration_s / dt_eff)))


def plan_simulation_resources(
    config: CollisionConfiguration,
    fidelity: FidelityPreset = "high",
    override_target_particles: int | None = None,
    override_n_snapshots: int | None = None,
    hw: HardwareCapabilities | None = None,
) -> SimulationPlan:
    """Calibrate particle count, duration, and snapshot schedule for detected CPU or CUDA GPU.

    When an NVIDIA CUDA GPU is active (`hw.compute_backend == "cuda"`), scales particle
    resolution dynamically using free VRAM, free system RAM, and free disk space
    (up to 1,000,000 particles in Research Mode on 8 GB+ GPUs like RTX 3050 Desktop).
    On CPU-only machines, uses the empirically calibrated Numba Solver v2 runtime model.

    Args:
        config: Canonical collision configuration with target/impactor profiles and kinematics.
        fidelity: Requested output cadence tier (`"high"`, `"higher"`, or `"research"`).
        override_target_particles: Optional advanced override for target particle count.
        override_n_snapshots: Optional override for scheduled snapshot count (must obey tier band).
        hw: Optional `HardwareCapabilities` override (defaults to startup-detected hardware).

    Returns:
        Fully populated `SimulationPlan` with particle counts, runtime estimates, and feasibility.
    """
    hw_cap = hw or get_hardware_capabilities()
    threads = hw_cap.configured_cpu_threads or hw_cap.cpu_logical_threads
    avail_gb = hw_cap.available_ram_gb
    free_disk_gb = hw_cap.free_disk_gb
    kin = config.kinematics
    m_tar = kin.target_mass_earth
    m_imp = kin.impactor_mass_earth
    gamma_raw = m_imp / max(m_tar, 1e-12)
    mass_ratio_min = min(m_tar, m_imp) / max(m_tar, m_imp, 1e-12)

    bench = load_benchmark_profile()
    is_calibrated = bench is not None
    if bench is None:
        bench = _default_v2_benchmark(threads)

    use_cuda = hw_cap.compute_backend == "cuda" and hw_cap.cuda_available
    swift_bin = settings.swift_executable or shutil.which("swift")
    if swift_bin:
        solver_id = "swift_planetary"
        solver_label = f"External SWIFT Planetary SPH ({swift_bin})"
    elif use_cuda:
        solver_id = "cuda_planetary_sph"
        solver_label = (
            f"ImpactTrace CUDA Planetary SPH v2 ({hw_cap.gpu_name}, {hw_cap.vram_total_gb:.1f} GB VRAM)"
        )
    else:
        solver_id = "numba_planetary_sph"
        solver_label = (
            f"ImpactTrace Planetary SPH v2 "
            f"(Wendland C² grad-h + Barnes-Hut O(N log N) + Tillotson/M-ANEOS, {threads} CPU threads)"
        )

    # Physical simulation duration from analytical contact time + dynamical reaccumulation timescale
    init_sep_radii = 2.2
    t_approach = float(kin.time_to_contact_s) if kin.time_to_contact_s is not None else (
        (init_sep_radii - 0.8) * kin.sum_radii_m / max(kin.contact_speed_m_s, 100.0)
    )
    t_dyn = kin.sum_radii_m / max(kin.mutual_escape_velocity_m_s, 100.0)

    if fidelity == "research":
        # Extended duration (18-20 t_dyn, 6-10 hr for Earth-Theia) + >=90 total snapshots (91 incl. t=0)
        duration_s = round(max(18000.0, min(43200.0, t_approach + 19.0 * t_dyn)), -2)
        n_snaps = 90
        sched_mode: Literal["uniform", "event_adaptive"] = "event_adaptive"
    elif fidelity == "higher":
        # Enhanced playback & analysis cadence: 60-65 total snapshots (62 incl. t=0)
        duration_s = round(max(10800.0, min(36000.0, t_approach + 15.5 * t_dyn)), -2)
        n_snaps = 61
        sched_mode = "event_adaptive"
    elif fidelity == "high":
        # Default/normal balance: 30-36 total snapshots (34 incl. t=0)
        duration_s = round(max(7200.0, min(32400.0, t_approach + 13.0 * t_dyn)), -2)
        n_snaps = 33
        sched_mode = "uniform"
    else:
        raise ValueError(
            f"Unsupported fidelity '{fidelity}'. Expected one of: 'high', 'higher', 'research'."
        )

    band_min, band_max = FIDELITY_SNAPSHOT_BANDS[fidelity]
    if override_n_snapshots is not None:
        total_req = override_n_snapshots + 1
        if total_req < band_min:
            raise ValueError(
                f"Requested n_snapshots={override_n_snapshots} ({total_req} total incl. t=0) "
                f"is below the promised minimum ({band_min}) for '{fidelity}' fidelity."
            )
        if band_max is not None and total_req > band_max:
            raise ValueError(
                f"Requested n_snapshots={override_n_snapshots} ({total_req} total incl. t=0) "
                f"exceeds the promised band ({band_min}-{band_max}) for '{fidelity}' fidelity."
            )
        n_snaps = override_n_snapshots

    expected_total_snaps = n_snaps + 1  # includes snapshot_0000.hdf5 at t=0

    # Target wall-clock budgets per fidelity mode (seconds)
    target_wall_s = {
        "high": 180.0,
        "higher": 390.0,
        "research": 750.0,  # ~12.5 min midpoint of 10-15 min Research Mode target
    }[fidelity]

    # Memory and disk hard ceilings (leaving OS headroom!)
    usable_ram_mb = max(256.0, min(avail_gb * 1024.0 * 0.60, max(256.0, (avail_gb - 1.5) * 1024.0)))
    max_n_by_ram = int(max(1500, (usable_ram_mb - 90.0) / max(bench.ram_mb_per_1k_particles, 0.5) * 1000.0))
    usable_disk_mb = max(100.0, free_disk_gb * 1024.0 * 0.25)
    # ~72 bytes/particle/snapshot with lzf compression
    max_n_by_disk = int(max(1500, (usable_disk_mb * 1024.0 * 1024.0) / max(72.0 * (n_snaps + 2), 1.0)))
    n_hard_cap = min(max_n_by_ram, max_n_by_disk, 120_000)

    gpu_bench = None
    if use_cuda:
        from impacttrace.sph.benchmark import load_gpu_benchmark_profile

        gpu_bench = load_gpu_benchmark_profile()
        is_gpu_calibrated = gpu_bench is not None
        if gpu_bench is None:
            gpu_bench = _default_gpu_benchmark(hw_cap.vram_total_gb)
        active_bench = gpu_bench
        est_source: Literal[
            "calibrated_gpu_benchmark",
            "prior_gpu_model",
            "calibrated_cpu_benchmark",
            "prior_cpu_model",
        ] = "calibrated_gpu_benchmark" if is_gpu_calibrated else "prior_gpu_model"
        is_calibrated = is_gpu_calibrated
    else:
        active_bench = bench
        est_source = "calibrated_cpu_benchmark" if is_calibrated else "prior_cpu_model"

    def _eval_wall_s(n_req: int) -> tuple[float, int, int]:
        """Estimate total wall-clock runtime (s), CFL step count, and post-SEAGen actual particle count.

        Uses the active backend's own empirical or prior scaling model (never a hard-coded
        CPU-to-GPU divisor).

        Args:
            n_req: Requested total particle count before SEAGen shell packing.

        Returns:
            Tuple `(estimated_wall_seconds, estimated_steps, predicted_actual_particles)`.
        """
        n_act = int(round(n_req * active_bench.seagen_packing_factor))
        steps = _estimate_steps_for_n(n_act, duration_s, kin.sum_radii_m, kin.contact_speed_m_s)
        t_step_ms = predict_step_ms(active_bench, n_act)
        t_io_s = (n_snaps + 1) * (active_bench.hdf5_ms_per_1k_particles * (n_act / 1000.0)) / 1000.0
        t_ic_post_s = 2.5 + 0.0004 * n_act
        return (steps * t_step_ms) / 1000.0 + t_io_s + t_ic_post_s, steps, n_act

    if override_target_particles is not None:
        max_allow = hw_cap.max_recommended_particles if use_cuda else settings.default_sph_max_particles_cpu
        n_tar = max(250, min(override_target_particles, max_allow))
        n_imp = max(150, int(round(n_tar * gamma_raw)))
        total_p = n_tar + n_imp
    elif use_cuda:
        # Invert the GPU runtime model via bisection (just like CPU!) bounded by VRAM/RAM/disk tier cap
        # so High finishes in ~60s (~24k-32k particles on RTX 3050), Higher in ~3 min, Research in ~8 min,
        # instead of blindly saturating VRAM with 90k particles on a 1 GB-free-RAM laptop!
        tier_cap = int(hw_cap.tier_particle_budgets.get(fidelity, 40_000))
        gpu_target_wall_s = {
            "high": 65.0,
            "higher": 180.0,
            "research": 480.0,
        }[fidelity]
        lo_n, hi_n = 4000, max(6000, tier_cap)
        for _ in range(18):
            mid_n = (lo_n + hi_n) // 2
            w_s, _, _ = _eval_wall_s(mid_n)
            if w_s <= gpu_target_wall_s:
                lo_n = mid_n
            else:
                hi_n = mid_n
        target_total = max(4000, min(lo_n, tier_cap))
        n_tar = max(500, int(round(target_total / (1.0 + gamma_raw))))
        n_imp = max(250, min(target_total - n_tar, int(round(n_tar * gamma_raw))))
        total_p = n_tar + n_imp
        if total_p > target_total and target_total >= 1000:
            scale_down = target_total / float(total_p)
            n_tar = max(500, int(round(n_tar * scale_down)))
            n_imp = max(250, target_total - n_tar)
            total_p = n_tar + n_imp
    else:
        # Invert empirical CPU T_wall(N) <= target_wall_s via bisection
        lo_n, hi_n = 1200, max(2000, n_hard_cap)
        for _ in range(18):
            mid_n = (lo_n + hi_n) // 2
            w_s, _, _ = _eval_wall_s(mid_n)
            if w_s <= target_wall_s:
                lo_n = mid_n
            else:
                hi_n = mid_n
        target_total = max(1600, min(lo_n, n_hard_cap))
        # Equal-mass allocation across target and impactor bounded strictly by target_total
        n_tar = max(300, int(round(target_total / (1.0 + gamma_raw))))
        n_imp = max(250, int(round(n_tar * gamma_raw)))
        if n_tar + n_imp > target_total and target_total >= 600:
            n_tar = max(300, target_total - n_imp)
        total_p = n_tar + n_imp

    est_runtime_s, est_steps, pred_actual_n = _eval_wall_s(total_p)
    est_vram_mb = round((pred_actual_n * 240.0 * 1.6) / (1024**2), 1) if use_cuda else 0.0
    unc = active_bench.fit_rel_uncertainty
    est_low = round(max(3.0, est_runtime_s * (1.0 - unc)), 1)
    est_high = round(est_runtime_s * (1.0 + unc), 1)
    est_storage_mb = round((pred_actual_n * 72.0 * (expected_total_snaps + 1)) / (1024**2), 2)
    est_ram_mb = round(max(65.0, (pred_actual_n / 1000.0) * bench.ram_mb_per_1k_particles + 85.0), 1)

    # Feasibility & minimum-resolution gate
    feasibility: Literal["feasible", "limited_resolution", "infeasible"] = "feasible"
    infeas_reason: str | None = None
    min_body_p = min(n_tar, n_imp)
    if est_ram_mb > avail_gb * 1024.0 * 0.85:
        feasibility = "infeasible"
        infeas_reason = (
            f"Estimated RAM ({est_ram_mb:.0f} MB) exceeds safe local ceiling ({avail_gb:.1f} GB available)."
        )
    elif est_storage_mb > free_disk_gb * 1024.0 * 0.50:
        feasibility = "infeasible"
        infeas_reason = (
            f"Estimated HDF5 snapshot storage ({est_storage_mb:.1f} MB for {expected_total_snaps} snapshots) "
            f"exceeds safe local disk budget ({free_disk_gb:.1f} GB free)."
        )
    elif min_body_p < 250 or (mass_ratio_min < 0.03 and total_p < 8000):
        feasibility = "limited_resolution"
        infeas_reason = (
            f"Extreme mass ratio ({mass_ratio_min:.4f}): smaller body has ~{min_body_p} particles. "
            "Use Higher or Research fidelity to resolve its differentiated core and mantle."
        )

    cal_tag = "empirically calibrated" if is_calibrated else "prior-estimated (run `impacttrace benchmark` to calibrate)"
    rationale = (
        f"Auto-configured '{fidelity}' fidelity ({cal_tag}): ~{total_p:,} requested "
        f"(~{pred_actual_n:,} actual after SEAGen shells: {n_tar:,} target + {n_imp:,} impactor) "
        f"over {duration_s/3600:.2f} hr ({expected_total_snaps} total {sched_mode} lzf-HDF5 snapshots incl. t=0, "
        f"~{est_steps:,} CFL steps) on {threads} CPU threads (~{est_runtime_s:.0f}s [{est_low:.0f}–{est_high:.0f}s])."
    )

    tradeoffs = [
        "Fidelity controls output snapshot cadence and resource budget; physical convergence depends on particle resolution, EOS, and timestep criteria.",
        "Uses Solver v2 O(N log N) Barnes-Hut self-gravity + spatial-hash Wendland C² grad-h SPH.",
        f"Estimated runtime uncertainty ±{int(unc * 100)}% ({est_low:.0f}–{est_high:.0f}s); OS RAM headroom preserved.",
        "Visualization display subsampling is strictly decoupled from simulation particle resolution.",
    ]
    if sched_mode == "event_adaptive":
        tradeoffs.append(
            f"'{fidelity}' mode uses event-adaptive snapshot cadence: dense (~55% of frames) around contact & peak shock."
        )

    return SimulationPlan(
        fidelity=fidelity,
        fidelity_policy_version="2.0.0",
        compute_backend="cuda" if use_cuda else "cpu",
        requested_backend="auto",
        planned_backend="swift" if swift_bin else ("cuda" if use_cuda else "cpu"),
        runtime_estimate_source=est_source,
        gpu_name=hw_cap.gpu_name if use_cuda else None,
        vram_total_gb=hw_cap.vram_total_gb if use_cuda else 0.0,
        estimated_vram_mb=est_vram_mb,
        solver_id=solver_id,
        solver_label=solver_label,
        cpu_logical_threads=threads,
        available_ram_gb=avail_gb,
        free_disk_gb=free_disk_gb,
        n_particles_target=n_tar,
        n_particles_impactor=n_imp,
        total_particles=total_p,
        predicted_actual_particles=pred_actual_n,
        initial_separation_radii=init_sep_radii,
        duration_seconds=duration_s,
        duration_hours=round(duration_s / 3600.0, 2),
        n_snapshots=n_snaps,
        expected_total_snapshots=expected_total_snaps,
        snapshot_band_min=band_min,
        snapshot_band_max=band_max,
        snapshot_schedule_mode=sched_mode,
        estimated_steps=est_steps,
        estimated_runtime_seconds=round(est_runtime_s, 1),
        estimated_runtime_low_s=est_low,
        estimated_runtime_high_s=est_high,
        estimated_storage_mb=est_storage_mb,
        estimated_ram_mb=est_ram_mb,
        is_empirically_calibrated=is_calibrated,
        feasibility_status=feasibility,
        infeasibility_reason=infeas_reason,
        resolution_rationale=rationale,
        tradeoff_notes=tradeoffs,
    )
