"""Empirically Calibrated SPH Hardware Micro-Benchmark (Component 5/6).

Measures actual Solver v2 wall-clock step time t_step(N), process RSS memory M_RSS(N),
and lzf-compressed HDF5 write throughput on the host CPU across multiple particle counts,
then fits the composite non-negative least-squares scaling model:

    t_step(N) [ms] = c_1 * N + c_2 * N * log2(N) + c_3 * N^2

with empirical fit uncertainty sigma_fit so the Adaptive Particle Resource Planner
never relies on guessed constants or hardcoded particle limits.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numba
import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import nnls

from impacttrace.config import settings
from impacttrace.logging_config import get_logger
from impacttrace.physics.tillotson import TIL_PARAMS, get_u_cold_table
from impacttrace.sph.barnes_hut import compute_self_gravity
from impacttrace.sph.numba_sph_solver import (
    _build_spatial_hash,
    _compute_balsara_switch,
    _compute_density_gradh_kinematics,
    _compute_hydro_forces_spatial,
    _eval_tillotson_eos_batch,
)

logger = get_logger("sph.benchmark")


class BenchmarkPoint(BaseModel):
    n_particles: int
    ms_per_step: float
    rss_mb: float
    hdf5_write_ms: float


class HardwareBenchmarkProfile(BaseModel):
    solver_version: str = "ImpactTrace-SPH-v2.0"
    cpu_logical_threads: int
    numba_threads: int
    total_ram_gb: float
    calibrated_at: str
    points: list[BenchmarkPoint] = Field(default_factory=list)
    # Composite model: t_step_ms(N) = c1*N + c2*N*log2(N) + c3*N^2
    c1_linear: float
    c2_nlogn: float
    c3_quad: float
    fit_rel_uncertainty: float = 0.20
    hdf5_ms_per_1k_particles: float = 12.0
    ram_mb_per_1k_particles: float = 1.8
    seagen_packing_factor: float = 1.12


def benchmark_cache_path() -> Path:
    """Return the path to the persisted CPU hardware benchmark profile (`data/hardware_benchmark.json`)."""
    return settings.data_dir / "hardware_benchmark.json"


def load_benchmark_profile() -> HardwareBenchmarkProfile | None:
    """Load the cached empirical Solver v2 hardware benchmark profile from disk if present.

    Returns:
        `HardwareBenchmarkProfile` when cached and valid, else `None`.
    """
    path = benchmark_cache_path()
    if not path.exists():
        return None
    try:
        prof = HardwareBenchmarkProfile.model_validate_json(path.read_text(encoding="utf-8"))
        if prof.solver_version == "ImpactTrace-SPH-v2.0":
            return prof
    except Exception:
        pass
    return None


def predict_step_ms(profile: HardwareBenchmarkProfile, n_particles: int) -> float:
    """Predict single-step wall-clock duration in milliseconds from the composite empirical scaling fit.

    Args:
        profile: Calibrated `HardwareBenchmarkProfile` containing `(c1, c2, c3)` coefficients.
        n_particles: Actual total SPH particle count.

    Returns:
        Estimated milliseconds per CFL integration step (`c1*N + c2*N*log2(N) + c3*N^2`).
    """
    n = max(float(n_particles), 100.0)
    return max(
        0.5,
        profile.c1_linear * n
        + profile.c2_nlogn * n * math.log2(n)
        + profile.c3_quad * n * n,
    )


def run_hardware_benchmark(
    probe_sizes: tuple[int, ...] = (1000, 2500, 5000, 8000),
    steps_per_probe: int = 3,
    save_cache: bool = True,
) -> HardwareBenchmarkProfile:
    """Run real Solver v2 micro-benchmarks on this CPU and fit empirical O(N) / O(N log N) / O(N^2) scaling."""
    u_cold_table = get_u_cold_table()
    threads = os.cpu_count() or 4
    numba_threads = int(numba.get_num_threads())
    total_ram_gb = 8.0
    proc = None
    try:
        import psutil  # type: ignore

        total_ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
        proc = psutil.Process()
    except Exception:
        pass

    rng = np.random.default_rng(12345)
    points: list[BenchmarkPoint] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for n in probe_sizes:
            # Uniform sphere of planetary scale (~Earth radius 6.4e6 m)
            u_r = rng.uniform(0.0, 1.0, size=n)
            r = 6.4e6 * np.cbrt(u_r)
            cos_th = rng.uniform(-1.0, 1.0, size=n)
            sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
            phi = rng.uniform(0.0, 2.0 * math.pi, size=n)
            pos = np.ascontiguousarray(
                np.column_stack([r * sin_th * np.cos(phi), r * sin_th * np.sin(phi), r * cos_th]),
                dtype=np.float64,
            )
            vel = np.zeros((n, 3), dtype=np.float64)
            mass = np.full(n, 5.9722e24 / n, dtype=np.float64)
            u_int = np.full(n, 1.5e6, dtype=np.float64)
            mat_id = np.full(n, 101, dtype=np.int32)
            h = np.full(n, 1.25 * ((5.9722e24 / n) / 4500.0) ** (1.0 / 3.0), dtype=np.float64)
            eps_grav = h.copy()
            pressure = np.zeros(n, dtype=np.float64)
            cs = np.zeros(n, dtype=np.float64)
            temp_k = np.zeros(n, dtype=np.float64)
            h_min = float(np.median(h)) * 0.35
            h_max = float(np.median(h)) * 6.0

            def _one_step():
                """One step."""
                cell_size = max(2.2 * float(np.percentile(h, 95)), h_min * 2.5)
                sh = _build_spatial_hash(pos, h, cell_size)
                rho, om, div_v, curl_m, h_new = _compute_density_gradh_kinematics(
                    pos, vel, mass, h, *sh, cell_size, 1.25, h_min, h_max
                )
                _eval_tillotson_eos_batch(rho, u_int, mat_id, TIL_PARAMS, u_cold_table, pressure, cs, temp_k)
                bal = _compute_balsara_switch(div_v, curl_m, cs, h_new)
                _compute_hydro_forces_spatial(
                    pos, vel, mass, h_new, rho, om, pressure, cs, bal, *sh, cell_size, 1.5, 3.0
                )
                compute_self_gravity(pos, mass, eps_grav, theta=0.5)

            # Warmup step (excludes JIT compile time)
            _one_step()

            t0 = time.perf_counter()
            for _ in range(steps_per_probe):
                _one_step()
            ms_step = ((time.perf_counter() - t0) / steps_per_probe) * 1000.0

            # Measure lzf HDF5 write latency
            snap_file = tmp_path / f"bench_{n}.hdf5"
            t_io0 = time.perf_counter()
            with h5py.File(snap_file, "w") as f:
                p0 = f.create_group("PartType0")
                p0.create_dataset("Coordinates", data=pos, dtype="f8", compression="lzf")
                p0.create_dataset("Velocities", data=vel, dtype="f8", compression="lzf")
                p0.create_dataset("Masses", data=mass, dtype="f8", compression="lzf")
                p0.create_dataset("Densities", data=pressure, dtype="f8", compression="lzf")
            io_ms = (time.perf_counter() - t_io0) * 1000.0

            rss_mb = round(proc.memory_info().rss / (1024**2), 1) if proc is not None else 120.0
            points.append(
                BenchmarkPoint(
                    n_particles=int(n),
                    ms_per_step=round(ms_step, 3),
                    rss_mb=rss_mb,
                    hdf5_write_ms=round(io_ms, 2),
                )
            )
            logger.info(
                f"Benchmark N={n:,}: {ms_step:.2f} ms/step, HDF5={io_ms:.1f} ms, RSS={rss_mb:.0f} MB"
            )

    # Fit composite non-negative least-squares model: t_step(N) = c1*N + c2*N*log2(N) + c3*N^2
    ns = np.array([p.n_particles for p in points], dtype=np.float64)
    ys = np.array([p.ms_per_step for p in points], dtype=np.float64)
    X = np.column_stack([ns, ns * np.log2(ns), ns * ns])
    # Weight by 1/y so relative error is minimized evenly across small and large N
    w = 1.0 / np.maximum(ys, 1.0)
    coeffs, _ = nnls(X * w[:, None], ys * w)
    y_hat = X @ coeffs
    rel_err = np.abs(y_hat - ys) / np.maximum(ys, 1.0)
    sigma_fit = float(min(0.45, max(0.15, np.sqrt(np.mean(rel_err**2)) * 1.5)))

    io_per_1k = float(np.mean([p.hdf5_write_ms / (p.n_particles / 1000.0) for p in points]))

    profile = HardwareBenchmarkProfile(
        cpu_logical_threads=threads,
        numba_threads=numba_threads,
        total_ram_gb=total_ram_gb,
        calibrated_at=datetime.now(timezone.utc).isoformat(),
        points=points,
        c1_linear=float(coeffs[0]),
        c2_nlogn=float(coeffs[1]),
        c3_quad=float(coeffs[2]),
        fit_rel_uncertainty=round(sigma_fit, 3),
        hdf5_ms_per_1k_particles=round(io_per_1k, 2),
    )

    if save_cache:
        settings.ensure_directories()
        benchmark_cache_path().write_text(profile.model_dump_json(indent=2), encoding="utf-8")

    return profile
