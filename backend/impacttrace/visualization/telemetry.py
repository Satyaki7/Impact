"""Precomputed Target-Body Telemetry & Consistent Color-Scale Extractor for SPH Snapshots.

Strict scientific rules:
1. NEVER modifies SPH physics, EOS, gravity, ICs, or remnant algorithms.
2. Computes target-body-only measurements using explicit particle provenance:
   - Primary: `PartType0/BodyIDs == 0` (target-origin particle population).
   - Fallback (legacy snapshots): `PartType0/ParticleIDs <= Header.ImpactTrace_TargetParticles`.
   - If no provenance exists: marks `provenance_available = False` and returns `None`
     metrics rather than silently substituting global particle maxima.
3. Optional secondary definition (`bound_target_remnant`): when `Potentials` is present,
   computes metrics on gravitationally bound target-origin particles (epsilon_i < 0 about
   the deepest-potential target body), kept strictly separate from `target_origin`.
4. Excludes NaN, Inf, non-positive mass, non-positive temperature, and vacuum/invalid
   density particles from statistics without fabricating values.
5. Precomputes fixed global temperature and density color-scale bounds across all
   snapshots so playback never autoscales frame-by-frame.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from impacttrace.physics.constants import M_EARTH_KG
from impacttrace.physics.tillotson import compute_temperatures_array

VACUUM_DENSITY_THRESHOLD_KG_M3 = 10.0


def _nice_upper_bound(val: float, floor_val: float) -> float:
    """Round an upper scale bound up to a clean scientific tick value."""
    v = max(float(val), float(floor_val))
    if not math.isfinite(v) or v <= 0.0:
        return floor_val
    exp = math.floor(math.log10(v))
    base = 10.0**exp
    mant = v / base
    for step in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if mant <= step:
            return round(step * base, 6)
    return round(10.0 * base, 6)


def resolve_target_origin_mask(
    f: h5py.File,
    fallback_n_target: int | None = None,
) -> tuple[np.ndarray | None, str, str]:
    """Identify target-origin particles from explicit HDF5 provenance metadata.

    Returns (boolean_mask_or_none, provenance_source, provenance_note).
    """
    p0 = f["PartType0"]
    n = int(p0["Masses"].shape[0])

    if "BodyIDs" in p0:
        body_ids = np.asarray(p0["BodyIDs"][:], dtype=np.int8)
        if len(body_ids) == n:
            mask = body_ids == 0
            if np.any(mask):
                return (
                    mask,
                    "BodyIDs==0",
                    "Target-origin particle population tracked via PartType0/BodyIDs == 0.",
                )

    hdr = f["Header"].attrs if "Header" in f else {}
    n_tar_hdr = hdr.get("ImpactTrace_TargetParticles", fallback_n_target)
    if n_tar_hdr is not None and int(n_tar_hdr) > 0 and "ParticleIDs" in p0:
        n_tar_int = int(n_tar_hdr)
        pids = np.asarray(p0["ParticleIDs"][:], dtype=np.int64)
        if len(pids) == n and n_tar_int < n:
            mask = (pids >= 1) & (pids <= n_tar_int)
            if np.any(mask):
                return (
                    mask,
                    "ParticleIDs<=N_target",
                    f"Target-origin particle population tracked via ParticleIDs in [1, {n_tar_int}].",
                )

    return (
        None,
        "unavailable",
        "Snapshot lacks BodyIDs and target ParticleID range; target-only telemetry unavailable (global maxima refused).",
    )


def compute_population_metrics(
    masses: np.ndarray,
    temperatures_k: np.ndarray,
    densities_kg_m3: np.ndarray,
    mask: np.ndarray,
    vacuum_threshold_kg_m3: float = VACUUM_DENSITY_THRESHOLD_KG_M3,
) -> dict[str, Any]:
    """Compute exact target-population temperature & density statistics, excluding invalid/vacuum values."""
    sel_count = int(np.sum(mask))
    if sel_count == 0:
        return {
            "t_max_k": None,
            "t_mean_k": None,
            "rho_max_kg_m3": None,
            "rho_mean_kg_m3": None,
            "contributing_particles": 0,
            "contributing_mass_kg": 0.0,
            "contributing_mass_earth": 0.0,
            "valid_temp_particles": 0,
            "valid_density_particles": 0,
            "invalid_particle_count": 0,
        }

    m = masses[mask]
    t = temperatures_k[mask]
    r = densities_kg_m3[mask]

    valid_m = np.isfinite(m) & (m > 0.0)
    valid_t = valid_m & np.isfinite(t) & (t > 0.0)
    valid_r = valid_m & np.isfinite(r) & (r >= vacuum_threshold_kg_m3)
    valid_both = valid_t & valid_r

    invalid_count = int(sel_count - np.sum(valid_both))
    contrib_mass_kg = float(np.sum(m[valid_m])) if np.any(valid_m) else 0.0

    if np.any(valid_t):
        m_t = m[valid_t]
        t_v = t[valid_t]
        t_max = round(float(np.max(t_v)), 2)
        t_mean = round(float(np.sum(m_t * t_v) / np.sum(m_t)), 2)
    else:
        t_max = None
        t_mean = None

    if np.any(valid_r):
        m_r = m[valid_r]
        r_v = r[valid_r]
        rho_max = round(float(np.max(r_v)), 2)
        rho_mean = round(float(np.sum(m_r * r_v) / np.sum(m_r)), 2)
    else:
        rho_max = None
        rho_mean = None

    return {
        "t_max_k": t_max,
        "t_mean_k": t_mean,
        "rho_max_kg_m3": rho_max,
        "rho_mean_kg_m3": rho_mean,
        "contributing_particles": int(np.sum(valid_m)),
        "contributing_mass_kg": contrib_mass_kg,
        "contributing_mass_earth": round(contrib_mass_kg / M_EARTH_KG, 6),
        "valid_temp_particles": int(np.sum(valid_t)),
        "valid_density_particles": int(np.sum(valid_r)),
        "invalid_particle_count": invalid_count,
    }


def _compute_bound_target_remnant_mask(
    f: h5py.File,
    target_mask: np.ndarray,
    masses: np.ndarray,
) -> np.ndarray | None:
    """Identify gravitationally bound target-origin particles using saved Potentials or RemnantIDs.

    Returns boolean mask if computable without running an expensive O(N^2) gravity pass,
    else None.
    """
    p0 = f["PartType0"]
    if "RemnantIDs" in p0:
        rem_ids = np.asarray(p0["RemnantIDs"][:], dtype=np.int32)
        if len(rem_ids) == len(masses):
            # Find which positive RemnantID holds the most target-origin mass
            tar_rems = rem_ids[target_mask & (rem_ids > 0)]
            if len(tar_rems) > 0:
                uniq = np.unique(tar_rems)
                best_id = max(
                    uniq,
                    key=lambda rid: float(np.sum(masses[target_mask & (rem_ids == rid)])),
                )
                return target_mask & (rem_ids == best_id)

    if "Potentials" in p0 and "Velocities" in p0:
        phi = np.asarray(p0["Potentials"][:], dtype=np.float64)
        vel = np.asarray(p0["Velocities"][:], dtype=np.float64)
        if len(phi) == len(masses) and np.all(np.isfinite(phi)):
            tar_idx = np.flatnonzero(target_mask)
            if len(tar_idx) < 10:
                return None
            # Anchor COM velocity on the deepest-potential 25% of target-origin particles
            k_core = max(10, len(tar_idx) // 4)
            core_local = np.argpartition(phi[tar_idx], k_core - 1)[:k_core]
            core_idx = tar_idx[core_local]
            m_core = masses[core_idx]
            v_com = np.sum(m_core[:, None] * vel[core_idx], axis=0) / max(float(np.sum(m_core)), 1.0)
            ke_spec = 0.5 * np.sum((vel - v_com) ** 2, axis=1)
            bound = target_mask & ((ke_spec + phi) < 0.0)
            if np.any(bound):
                return bound

    return None


def extract_snapshot_target_telemetry(
    snapshot_path: str | Path,
    frame_index: int,
    fallback_n_target: int | None = None,
) -> tuple[dict[str, Any], float, float]:
    """Extract target-body telemetry and global valid p99.5 (T, rho) from one HDF5 snapshot.

    Returns (telemetry_entry, frame_p995_temp_k, frame_p995_rho_kg_m3).
    """
    path = Path(snapshot_path)
    with h5py.File(path, "r") as f:
        hdr = f["Header"].attrs if "Header" in f else {}
        t_s = float(hdr.get("Time", 0.0))
        p0 = f["PartType0"]
        masses = np.asarray(p0["Masses"][:], dtype=np.float64)
        rho = np.asarray(p0["Densities"][:], dtype=np.float64)
        mats = np.asarray(p0["MaterialIDs"][:], dtype=np.int32) if "MaterialIDs" in p0 else np.full(len(masses), 101, dtype=np.int32)
        if "Temperatures" in p0:
            temp_k = np.asarray(p0["Temperatures"][:], dtype=np.float64)
        elif "InternalEnergies" in p0:
            u_int = np.asarray(p0["InternalEnergies"][:], dtype=np.float64)
            temp_k = compute_temperatures_array(u_int, rho, mats)
        else:
            temp_k = np.full(len(masses), np.nan, dtype=np.float64)

        target_mask, prov_source, prov_note = resolve_target_origin_mask(f, fallback_n_target)

        # Robust global visual scale percentiles (used ONLY for fixed color-map bounds, NEVER for target chart!)
        valid_t_all = temp_k[np.isfinite(temp_k) & (temp_k > 0.0)]
        valid_r_all = rho[np.isfinite(rho) & (rho >= VACUUM_DENSITY_THRESHOLD_KG_M3)]
        p995_t = float(np.percentile(valid_t_all, 99.5)) if len(valid_t_all) else 8000.0
        p995_r = float(np.percentile(valid_r_all, 99.5)) if len(valid_r_all) else 12000.0

        if target_mask is None:
            entry: dict[str, Any] = {
                "frame_index": frame_index,
                "snapshot_name": path.name,
                "time_s": round(t_s, 2),
                "time_hours": round(t_s / 3600.0, 4),
                "provenance_available": False,
                "provenance_mode": "unavailable",
                "provenance_source": prov_source,
                "provenance_note": prov_note,
                "target_origin": None,
                "largest_remnant_target_bound": None,
            }
            return entry, p995_t, p995_r

        tar_metrics = compute_population_metrics(masses, temp_k, rho, target_mask)
        bound_mask = _compute_bound_target_remnant_mask(f, target_mask, masses)
        bound_metrics = (
            compute_population_metrics(masses, temp_k, rho, bound_mask)
            if bound_mask is not None
            else None
        )

        entry = {
            "frame_index": frame_index,
            "snapshot_name": path.name,
            "time_s": round(t_s, 2),
            "time_hours": round(t_s / 3600.0, 4),
            "provenance_available": True,
            "provenance_mode": "target_origin",
            "provenance_source": prov_source,
            "provenance_note": prov_note,
            "target_origin": tar_metrics,
            "largest_remnant_target_bound": bound_metrics,
        }
        return entry, p995_t, p995_r


def build_timeline_telemetry_and_scales(
    snapshot_paths: list[str],
    fallback_n_target: int | None = None,
) -> dict[str, Any]:
    """Precompute per-snapshot target-body telemetry and fixed playback color-map scales."""
    valid_paths = [sp for sp in snapshot_paths if Path(sp).exists()]
    series: list[dict[str, Any]] = []
    max_p995_t = 6000.0
    max_p995_r = 10000.0

    for idx, sp in enumerate(valid_paths):
        entry, p995_t, p995_r = extract_snapshot_target_telemetry(
            sp, idx, fallback_n_target=fallback_n_target
        )
        series.append(entry)
        if math.isfinite(p995_t):
            max_p995_t = max(max_p995_t, p995_t)
        if math.isfinite(p995_r):
            max_p995_r = max(max_p995_r, p995_r)

    provenance_available = any(e.get("provenance_available") for e in series)
    bound_available = any(e.get("largest_remnant_target_bound") is not None for e in series)
    prov_source = series[0]["provenance_source"] if series else "unavailable"
    prov_note = series[0]["provenance_note"] if series else "No snapshots available."

    color_scales = {
        "temperature": {
            "normalization": "log10",
            "min_k": 250.0,
            "max_k": _nice_upper_bound(max_p995_t, 8000.0),
            "unit": "K",
        },
        "density": {
            "normalization": "log10",
            "min_kg_m3": VACUUM_DENSITY_THRESHOLD_KG_M3,
            "max_kg_m3": _nice_upper_bound(max_p995_r, 12000.0),
            "vacuum_threshold_kg_m3": VACUUM_DENSITY_THRESHOLD_KG_M3,
            "unit": "kg/m³",
        },
    }

    return {
        "provenance_available": provenance_available,
        "bound_remnant_available": bound_available,
        "provenance_source": prov_source,
        "provenance_note": prov_note,
        "series": series,
        "color_scales": color_scales,
    }
