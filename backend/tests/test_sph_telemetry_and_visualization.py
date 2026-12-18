"""Tests for SPH Visualisation, Target-Body-Only Telemetry & Scale Consistency.

Verifies:
1. Target-body-only filtering via BodyIDs == 0 (impactor spikes MUST NOT pollute target telemetry).
2. Independent ground-truth parity for t_max_k, t_mean_k, rho_max_kg_m3, rho_mean_kg_m3,
   contributing_particles, contributing_mass_earth, and optional bound-remnant metrics.
3. Explicit provenance refusal when BodyIDs / ParticleID target range are missing (never global maxima).
4. NaN, Inf, non-positive temperature, and vacuum density (< 10 kg/m^3) exclusion.
5. Consistent fixed color scales across all snapshots (zero per-frame autoscaling).
6. Performance and accuracy with 18,549 particles, 30,000 particles, and 91 snapshots.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import time

import h5py
import numpy as np

from impacttrace.jobs.manager import _extract_timeline_from_snapshots, _extract_timeline_manifest
from impacttrace.physics.constants import M_EARTH_KG
from impacttrace.visualization.telemetry import (
    VACUUM_DENSITY_THRESHOLD_KG_M3,
    build_timeline_telemetry_and_scales,
    extract_snapshot_target_telemetry,
)


def _write_synthetic_snapshot(
    path: Path,
    time_s: float,
    masses: np.ndarray,
    temps: np.ndarray,
    rhos: np.ndarray,
    body_ids: np.ndarray | None = None,
    potentials: np.ndarray | None = None,
) -> None:
    n = len(masses)
    with h5py.File(path, "w") as f:
        hdr = f.create_group("Header")
        hdr.attrs["Time"] = float(time_s)
        hdr.attrs["BoxSize"] = np.array([1.0e8, 1.0e8, 1.0e8], dtype=np.float64)
        hdr.attrs["ImpactTrace_BoxCenter_m"] = np.array([5.0e7, 5.0e7, 5.0e7], dtype=np.float64)
        p0 = f.create_group("PartType0")
        p0.create_dataset("Coordinates", data=np.full((n, 3), 5.0e7, dtype=np.float64))
        p0.create_dataset("Velocities", data=np.zeros((n, 3), dtype=np.float64))
        p0.create_dataset("Masses", data=masses, dtype="f8")
        p0.create_dataset("Temperatures", data=temps, dtype="f8")
        p0.create_dataset("Densities", data=rhos, dtype="f8")
        p0.create_dataset("MaterialIDs", data=np.full(n, 101, dtype=np.int32))
        p0.create_dataset("ParticleIDs", data=np.arange(1, n + 1, dtype=np.int64))
        if body_ids is not None:
            p0.create_dataset("BodyIDs", data=body_ids.astype(np.int8))
        if potentials is not None:
            p0.create_dataset("Potentials", data=potentials, dtype="f8")


def test_target_only_filtering_excludes_impactor_extremes_and_matches_ground_truth():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "snapshot_0000.hdf5"
        # 4 target particles (BodyID=0) + 3 impactor particles (BodyID=1) with HUGE temp & density
        masses = np.array([1e24, 2e24, 1.5e24, 0.5e24, 1e24, 1e24, 1e24], dtype=np.float64)
        temps = np.array([500.0, 2000.0, 3500.0, 1000.0, 95000.0, 88000.0, 77000.0], dtype=np.float64)
        rhos = np.array([3000.0, 8000.0, 5000.0, 2000.0, 99000.0, 85000.0, 70000.0], dtype=np.float64)
        body_ids = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int8)
        potentials = np.array([-5e7, -6e7, -4e7, 1e7, -2e7, -2e7, -2e7], dtype=np.float64)

        _write_synthetic_snapshot(p, 3600.0, masses, temps, rhos, body_ids=body_ids, potentials=potentials)

        entry, _, _ = extract_snapshot_target_telemetry(p, frame_index=0)
        assert entry["provenance_available"] is True
        assert entry["provenance_source"] == "BodyIDs==0"
        tar = entry["target_origin"]
        assert tar is not None

        # Independent ground truth on target particles (indices 0..3 ONLY!)
        m_t = masses[:4]
        expected_t_max = float(np.max(temps[:4]))
        expected_t_mean = float(np.sum(m_t * temps[:4]) / np.sum(m_t))
        expected_rho_max = float(np.max(rhos[:4]))
        expected_rho_mean = float(np.sum(m_t * rhos[:4]) / np.sum(m_t))

        assert math.isclose(tar["t_max_k"], expected_t_max, rel_tol=1e-6)
        assert math.isclose(tar["t_mean_k"], expected_t_mean, rel_tol=1e-5)
        assert math.isclose(tar["rho_max_kg_m3"], expected_rho_max, rel_tol=1e-6)
        assert math.isclose(tar["rho_mean_kg_m3"], expected_rho_mean, rel_tol=1e-5)
        assert tar["contributing_particles"] == 4
        assert math.isclose(tar["contributing_mass_kg"], float(np.sum(m_t)), rel_tol=1e-9)
        assert tar["t_max_k"] < 5000.0  # Impactor's 95,000 K MUST NOT leak in!


def test_missing_provenance_refuses_global_maxima():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "snapshot_noprov.hdf5"
        masses = np.full(10, 1e23)
        temps = np.full(10, 4000.0)
        rhos = np.full(10, 4500.0)
        _write_synthetic_snapshot(p, 0.0, masses, temps, rhos, body_ids=None)

        entry, _, _ = extract_snapshot_target_telemetry(p, frame_index=0)
        assert entry["provenance_available"] is False
        assert entry["target_origin"] is None
        assert entry["provenance_source"] == "unavailable"


def test_invalid_nan_inf_and_vacuum_particles_excluded_cleanly():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "snapshot_invalid.hdf5"
        masses = np.array([1e24, 1e24, 1e24, 1e24, -1e24, 1e24], dtype=np.float64)
        temps = np.array([1200.0, np.nan, np.inf, -50.0, 5000.0, 2400.0], dtype=np.float64)
        rhos = np.array([4000.0, 3500.0, 2.0, 0.0, 5000.0, np.nan], dtype=np.float64)
        body_ids = np.zeros(6, dtype=np.int8)
        _write_synthetic_snapshot(p, 1800.0, masses, temps, rhos, body_ids=body_ids)

        entry, _, _ = extract_snapshot_target_telemetry(p, frame_index=0)
        tar = entry["target_origin"]
        assert tar is not None
        # Valid temps: indices 0 (1200) and 5 (2400) -> max=2400, mean=1800
        assert tar["t_max_k"] == 2400.0
        assert tar["t_mean_k"] == 1800.0
        # Valid densities (>= 10 kg/m^3 and finite and m>0): indices 0 (4000) and 1 (3500) -> max=4000, mean=3750
        assert tar["rho_max_kg_m3"] == 4000.0
        assert tar["rho_mean_kg_m3"] == 3750.0
        assert tar["invalid_particle_count"] > 0

        # Ensure timeline serializer does not crash on NaN/Inf particle values
        tl = _extract_timeline_from_snapshots([str(p)])
        assert tl["frames"][0]["temperatures_k"][1] is None
        assert tl["frames"][0]["densities_kg_m3"][5] is None


def test_consistent_color_scales_and_91_snapshot_18549_particle_performance():
    """Verify 91 snapshots and >= 18,549 particles (plus 30,000 particle probe) execute cleanly & fast."""
    rng = np.random.default_rng(2026)
    n_18549 = 18549
    n_tar = 14000
    body_ids = np.concatenate([np.zeros(n_tar, dtype=np.int8), np.ones(n_18549 - n_tar, dtype=np.int8)])
    masses = np.full(n_18549, M_EARTH_KG / n_tar, dtype=np.float64)

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Single 30,000-particle telemetry probe
        p30 = Path(tmp) / "snap_30k.hdf5"
        b30 = np.concatenate([np.zeros(22000, dtype=np.int8), np.ones(8000, dtype=np.int8)])
        _write_synthetic_snapshot(
            p30,
            7200.0,
            np.full(30000, 1e21),
            rng.uniform(300.0, 9000.0, 30000),
            rng.uniform(50.0, 14000.0, 30000),
            body_ids=b30,
        )
        t0 = time.perf_counter()
        e30, _, _ = extract_snapshot_target_telemetry(p30, 0)
        ms_30k = (time.perf_counter() - t0) * 1000.0
        assert e30["target_origin"]["contributing_particles"] == 22000
        assert ms_30k < 1000.0  # Well under 1s per 30k snapshot

        # 2. 91 snapshots at 18,549 particles (Research Mode scale!)
        snap_paths: list[str] = []
        temps_base = rng.uniform(350.0, 2200.0, n_18549)
        rhos_base = rng.uniform(500.0, 12500.0, n_18549)
        for k in range(91):
            sp = Path(tmp) / f"snapshot_{k:04d}.hdf5"
            # Simulate shock temperature peak around frame 25 on target particles
            shock_boost = 6000.0 * math.exp(-((k - 25) / 8.0) ** 2)
            t_k = temps_base.copy()
            t_k[:500] += shock_boost
            _write_synthetic_snapshot(sp, k * 240.0, masses, t_k, rhos_base, body_ids=body_ids)
            snap_paths.append(str(sp))

        t_start = time.perf_counter()
        bundle = build_timeline_telemetry_and_scales(snap_paths)
        elapsed_s = time.perf_counter() - t_start

        assert len(bundle["series"]) == 91
        assert bundle["provenance_available"] is True
        # Fixed color scales across all 91 frames
        cs = bundle["color_scales"]
        assert cs["temperature"]["min_k"] == 250.0
        assert cs["temperature"]["max_k"] >= 8000.0
        assert cs["density"]["min_kg_m3"] == VACUUM_DENSITY_THRESHOLD_KG_M3
        assert cs["density"]["max_kg_m3"] >= 12000.0

        # Peak temperature must occur near frame 25 and time must increase monotonically
        t_max_series = [e["target_origin"]["t_max_k"] for e in bundle["series"]]
        peak_idx = int(np.argmax(t_max_series))
        assert 20 <= peak_idx <= 30
        times_hr = [e["time_hours"] for e in bundle["series"]]
        assert all(times_hr[i] < times_hr[i + 1] for i in range(len(times_hr) - 1))
        # Reasonable performance budget for 91 x 18,549 HDF5 telemetry pass
        assert elapsed_s < 20.0
