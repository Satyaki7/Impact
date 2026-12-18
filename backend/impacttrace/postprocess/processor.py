"""Component 7: Post-Impact Processing Engine.

Reads SWIFT/planetary HDF5 snapshots, runs iterative gravitational binding remnant
identification, separates the condensed primary planet from its gravitationally bound
orbiting disk and ballistic fallback (adapted from Canup 2004 / Postema `find_disk`),
tracks target vs. impactor provenance (`BodyIDs`), computes Roche-exterior mass and
the analytical Ida–Canup–Stewart satellite accretion bound, and produces a full
initial-vs-final conservation ledger.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numba import njit, prange

from impacttrace.normalization.normalizer import normalize_sph_postprocessed_result
from impacttrace.physics.constants import G_SI, M_EARTH_KG
from impacttrace.physics.diagnostics import compute_sph_conservation_diagnostics
from impacttrace.physics.formulas import estimate_rocky_radius_m
from impacttrace.postprocess.phase_analysis import classify_particle_phases
from impacttrace.schemas.common import ErrorCode, ImpactTraceError, Quantity
from impacttrace.schemas.result import DebrisResult, NormalizedImpactResult, RemnantResult
from impacttrace.schemas.simulation import SnapshotProcessRequest


# SWIFT / WoMa planetary MaterialID categories
_IRON_MAT_IDS = {100, 300, 401, 402}
_SILICATE_MAT_IDS = {101, 103, 202, 301, 400, 403}
_WATER_MAT_IDS = {102, 201, 302, 303, 304}


def _classify_material_fractions(
    masses: np.ndarray, mat_ids: np.ndarray | None
) -> tuple[float | None, float | None, float | None]:
    """Compute iron, silicate, and water mass fractions for a particle subset using WoMa/SWIFT material IDs.

    Args:
        masses: 1D float64 array of particle masses in kg.
        mat_ids: 1D int32 array of material identifiers.
        mask: Boolean selection mask for the remnant or debris population.

    Returns:
        Tuple `(iron_fraction, silicate_fraction, water_fraction)` summing to <= 1.0.
    """
    if mat_ids is None or len(masses) == 0:
        return None, None, None
    total = float(np.sum(masses))
    if total <= 0.0:
        return None, None, None
    fe = float(np.sum(masses[np.isin(mat_ids, list(_IRON_MAT_IDS))])) / total
    sil = float(np.sum(masses[np.isin(mat_ids, list(_SILICATE_MAT_IDS))])) / total
    wat = float(np.sum(masses[np.isin(mat_ids, list(_WATER_MAT_IDS))])) / total
    return round(fe, 5), round(sil, 5), round(wat, 5)


def _classify_body_origin(
    masses: np.ndarray, body_ids: np.ndarray | None
) -> tuple[float | None, float | None]:
    """Compute target-origin (`BodyID == 0`) vs. impactor-origin (`BodyID == 1`) mass fractions for a particle subset.

    Args:
        masses: 1D float64 array of particle masses in kg.
        body_ids: Optional 1D int8 array of provenance IDs (`0` = target, `1` = impactor).
        mask: Boolean selection mask.

    Returns:
        Tuple `(target_origin_fraction, impactor_origin_fraction)`, or `(None, None)` if provenance is absent.
    """
    if body_ids is None or len(masses) == 0:
        return None, None
    total = float(np.sum(masses))
    if total <= 0.0:
        return None, None
    tar_f = float(np.sum(masses[body_ids == 0])) / total
    imp_f = float(np.sum(masses[body_ids == 1])) / total
    return round(tar_f, 5), round(imp_f, 5)


@njit(parallel=True, cache=True)
def _softened_potential_numba(
    pos: np.ndarray,
    src_pos: np.ndarray,
    src_m: np.ndarray,
    softening_m: float,
) -> np.ndarray:
    """Exact Numba-parallel Plummer-softened gravitational potential (zero subsampling bias)."""
    n = pos.shape[0]
    ns = src_pos.shape[0]
    phi = np.zeros(n, dtype=np.float64)
    eps2 = softening_m * softening_m
    for i in prange(n):
        xi = pos[i, 0]
        yi = pos[i, 1]
        zi = pos[i, 2]
        acc = 0.0
        for j in range(ns):
            dx = xi - src_pos[j, 0]
            dy = yi - src_pos[j, 1]
            dz = zi - src_pos[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 > 1e-12:
                acc -= G_SI * src_m[j] / math.sqrt(r2 + eps2)
        phi[i] = acc
    return phi


def _softened_potential_subset(
    pos: np.ndarray,
    masses: np.ndarray,
    subset_mask: np.ndarray,
    softening_m: float,
) -> np.ndarray:
    """Compute exact softened gravitational potential at every particle due to `subset_mask`."""
    src_pos = np.ascontiguousarray(pos[subset_mask], dtype=np.float64)
    src_m = np.ascontiguousarray(masses[subset_mask], dtype=np.float64)
    if len(src_m) == 0:
        return np.zeros(len(pos), dtype=np.float64)
    return _softened_potential_numba(
        np.ascontiguousarray(pos, dtype=np.float64), src_pos, src_m, float(softening_m)
    )


def _read_snapshot_state(path: Path) -> dict[str, Any]:
    """Read core particle state and Header metadata from a SWIFT/ImpactTrace HDF5 snapshot."""
    with h5py.File(path, "r") as f:
        if "PartType0" not in f:
            raise ImpactTraceError(
                ErrorCode.POSTPROCESSING_INDETERMINATE,
                f"HDF5 file {path.name} does not contain SWIFT/GADGET 'PartType0' particle group.",
            )
        p0 = f["PartType0"]
        pos = np.asarray(p0["Coordinates"][:], dtype=np.float64)
        vel = np.asarray(p0["Velocities"][:], dtype=np.float64)
        masses = np.asarray(p0["Masses"][:], dtype=np.float64)
        u_int = np.asarray(p0["InternalEnergies"][:], dtype=np.float64) if "InternalEnergies" in p0 else None
        mat_ids = np.asarray(p0["MaterialIDs"][:], dtype=np.int32) if "MaterialIDs" in p0 else None
        densities = np.asarray(p0["Densities"][:], dtype=np.float64) if "Densities" in p0 else None
        h_arr = np.asarray(p0["SmoothingLengths"][:], dtype=np.float64) if "SmoothingLengths" in p0 else None
        potentials = np.asarray(p0["Potentials"][:], dtype=np.float64) if "Potentials" in p0 else None
        body_ids = np.asarray(p0["BodyIDs"][:], dtype=np.int8) if "BodyIDs" in p0 else None
        pressures = np.asarray(p0["Pressures"][:], dtype=np.float64) if "Pressures" in p0 else None
        temperatures = np.asarray(p0["Temperatures"][:], dtype=np.float64) if "Temperatures" in p0 else None

        hdr = f["Header"].attrs if "Header" in f else {}
        snap_time = float(hdr.get("Time", 0.0))
        box_center = hdr.get("ImpactTrace_BoxCenter_m", None)
        if box_center is not None:
            pos = pos - np.asarray(box_center, dtype=np.float64)
        elif "BoxSize" in hdr:
            bs = np.asarray(hdr["BoxSize"], dtype=np.float64)
            if bs.size >= 3 and np.all(bs > 0):
                pos = pos - 0.5 * bs[:3]
        requested_mass = hdr.get("ImpactTrace_RequestedMass_kg", None)

    return {
        "pos": pos,
        "vel": vel,
        "masses": masses,
        "u_int": u_int,
        "mat_ids": mat_ids,
        "densities": densities,
        "h": h_arr,
        "potentials": potentials,
        "body_ids": body_ids,
        "pressures": pressures,
        "temperatures": temperatures,
        "time_s": snap_time,
        "requested_mass_kg": float(requested_mass) if requested_mass is not None else None,
    }


def _separate_planet_and_bound_disk(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    densities: np.ndarray | None,
    mat_ids: np.ndarray | None,
    lr_bound_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Stage-2 Planet vs. Bound Orbiting Disk vs. Ballistic Fallback separator.

    Separates the gravitationally bound primary system (`lr_bound_mask`) into:
      1. `planet_mask`: condensed planet interior (r <= R_planet or low-angular-momentum bound core)
      2. `disk_mask`: bound orbiting disk (r > R_planet AND (periapsis q > R_planet OR circularized r_eq > 1.05 R_planet))
      3. `fallback_mask`: bound ballistic ejecta (r > R_planet and not rotationally supported)

    Returns (planet_mask, disk_mask, fallback_mask, disk_metrics_dict).
    """
    n = len(masses)
    planet_mask = lr_bound_mask.copy()
    disk_mask = np.zeros(n, dtype=bool)
    fallback_mask = np.zeros(n, dtype=bool)

    idx_all_bound = np.flatnonzero(lr_bound_mask)
    if len(idx_all_bound) < 10:
        return planet_mask, disk_mask, fallback_mask, {}

    # Iteratively refine condensed planet mass M_P, COM, and radius R_P (3 passes)
    r_p_est = 6.371e6
    for _ in range(4):
        m_p = float(np.sum(masses[planet_mask]))
        if m_p <= 0.0:
            break
        r_com = np.sum(masses[planet_mask, None] * pos[planet_mask], axis=0) / m_p
        v_com = np.sum(masses[planet_mask, None] * vel[planet_mask], axis=0) / m_p

        fe_p, _, wat_p = _classify_material_fractions(
            masses[planet_mask], mat_ids[planet_mask] if mat_ids is not None else None
        )
        r_zeng = estimate_rocky_radius_m(
            max(m_p / M_EARTH_KG, 1e-5),
            iron_fraction=fe_p if fe_p is not None else 0.30,
            water_fraction=wat_p or 0.0,
        )
        # Estimate condensed radius from dense planet particles (rho >= 1200 kg/m^3), capped by 1.35 * R_zeng
        rel_r_all = np.linalg.norm(pos[idx_all_bound] - r_com, axis=1)
        if densities is not None:
            dense = densities[idx_all_bound] >= 1200.0
            if np.sum(dense) >= 10:
                r_dense_95 = float(np.percentile(rel_r_all[dense], 95))
                r_p_est = min(max(r_zeng * 0.95, r_dense_95), r_zeng * 1.45)
            else:
                r_p_est = r_zeng * 1.1
        else:
            r_p_est = r_zeng * 1.1

        rel_pos = pos[idx_all_bound] - r_com
        rel_vel = vel[idx_all_bound] - v_com
        r_mag = np.linalg.norm(rel_pos, axis=1)
        v_sq = np.sum(rel_vel * rel_vel, axis=1)

        mu_p = G_SI * m_p
        eps = 0.5 * v_sq - mu_p / np.maximum(r_mag, 0.25 * r_p_est)
        j_vec = np.cross(rel_pos, rel_vel)
        j_mag = np.linalg.norm(j_vec, axis=1)
        r_eq = (j_mag * j_mag) / max(mu_p, 1.0)

        # Periapsis q = a * (1 - e) for bound Keplerian orbits around M_P
        a_orb = np.where(eps < -1.0, -mu_p / (2.0 * np.minimum(eps, -1.0)), 1e30)
        e_sq = np.maximum(0.0, 1.0 + (2.0 * eps * j_mag * j_mag) / max(mu_p * mu_p, 1.0))
        ecc = np.sqrt(e_sq)
        q_peri = a_orb * (1.0 - ecc)

        outside_planet = r_mag > r_p_est * 1.05
        is_disk_local = outside_planet & ((q_peri > r_p_est) | (r_eq > r_p_est * 1.05))
        is_fallback_local = outside_planet & (~is_disk_local)
        is_planet_local = ~outside_planet

        new_planet_mask = np.zeros(n, dtype=bool)
        new_disk_mask = np.zeros(n, dtype=bool)
        new_fallback_mask = np.zeros(n, dtype=bool)
        new_planet_mask[idx_all_bound[is_planet_local]] = True
        new_disk_mask[idx_all_bound[is_disk_local]] = True
        new_fallback_mask[idx_all_bound[is_fallback_local]] = True

        # Guard: never empty the planet
        if np.sum(new_planet_mask) < 10:
            break
        if np.array_equal(new_planet_mask, planet_mask):
            disk_mask = new_disk_mask
            fallback_mask = new_fallback_mask
            break
        planet_mask = new_planet_mask
        disk_mask = new_disk_mask
        fallback_mask = new_fallback_mask

    # Compute fluid Roche limit & Ida-Canup-Stewart analytical satellite accretion bound
    m_p_final = float(np.sum(masses[planet_mask]))
    r_com_f = np.sum(masses[planet_mask, None] * pos[planet_mask], axis=0) / max(m_p_final, 1.0)
    v_com_f = np.sum(masses[planet_mask, None] * vel[planet_mask], axis=0) / max(m_p_final, 1.0)
    rho_p = m_p_final / max((4.0 / 3.0) * math.pi * (r_p_est**3), 1.0)
    rho_sil = 3300.0
    a_roche = 2.9 * r_p_est * ((rho_p / rho_sil) ** (1.0 / 3.0))

    disk_m = float(np.sum(masses[disk_mask]))
    fallback_m = float(np.sum(masses[fallback_mask]))
    roche_ext_m = 0.0
    l_disk_mag = 0.0
    m_moon_ics_earth: float | None = None

    if np.any(disk_mask):
        d_rel_pos = pos[disk_mask] - r_com_f
        d_rel_vel = vel[disk_mask] - v_com_f
        d_r = np.linalg.norm(d_rel_pos, axis=1)
        d_j = np.cross(d_rel_pos, d_rel_vel)
        d_r_eq = np.sum(d_j * d_j, axis=1) / max(G_SI * m_p_final, 1.0)
        roche_ext_m = float(np.sum(masses[disk_mask][(d_r > a_roche) | (d_r_eq > a_roche)]))
        l_disk_vec = np.sum(masses[disk_mask, None] * d_j, axis=0)
        l_disk_mag = float(np.linalg.norm(l_disk_vec))
        # Ida, Canup & Stewart (1997) / Kokubo et al. (2000) analytical upper-bound estimate:
        # M_M ~ 1.9 * L_D / sqrt(G M_P a_R) - 1.15 * M_D  (analytic scaling, NOT confirmed Moon formation!)
        denom = math.sqrt(max(G_SI * m_p_final * a_roche, 1.0))
        m_ics_kg = max(0.0, 1.9 * (l_disk_mag / denom) - 1.15 * disk_m)
        m_moon_ics_earth = round(m_ics_kg / M_EARTH_KG, 6)

    return planet_mask, disk_mask, fallback_mask, {
        "planet_radius_m": round(r_p_est, 1),
        "roche_limit_m": round(a_roche, 1),
        "disk_mass_kg": disk_m,
        "fallback_mass_kg": fallback_m,
        "roche_exterior_mass_kg": roche_ext_m,
        "disk_angular_momentum_kg_m2_s": l_disk_mag,
        "ida_canup_stewart_moon_mass_earth": m_moon_ics_earth,
    }


def process_sph_snapshot(
    req: SnapshotProcessRequest,
    initial_mass_kg: float | None = None,
    requested_mass_kg: float | None = None,
    initial_snapshot_path: str | None = None,
) -> tuple[NormalizedImpactResult, dict[str, Any]]:
    """Analyze an HDF5 planetary SPH snapshot and identify remnants, bound disk, and conservation."""
    path = Path(req.snapshot_path)
    if not path.exists():
        raise ImpactTraceError(
            ErrorCode.ARTIFACT_MISSING,
            f"SPH snapshot file not found: {path}",
            field_paths=["snapshot_path"],
            http_status=404,
        )

    state = _read_snapshot_state(path)
    pos = state["pos"]
    vel = state["vel"]
    masses = state["masses"]
    u_int = state["u_int"]
    mat_ids = state["mat_ids"]
    densities = state["densities"]
    h_arr = state["h"]
    potentials = state["potentials"]
    body_ids = state["body_ids"]
    snap_time = state["time_s"]
    if requested_mass_kg is None:
        requested_mass_kg = state["requested_mass_kg"]

    if len(masses) == 0 or not np.all(np.isfinite(masses)):
        raise ImpactTraceError(
            ErrorCode.POSTPROCESSING_INDETERMINATE,
            "Snapshot contains empty or non-finite particle masses.",
        )

    # Match solver gravitational softening using actual snapshot SmoothingLengths when not overridden (B-11 fix)
    if req.softening_length_m is not None:
        softening_m = float(req.softening_length_m)
    elif h_arr is not None and len(h_arr) > 0:
        softening_m = float(max(1.0e4, np.median(h_arr)))
    else:
        softening_m = 2.5e5

    total_mass_kg = float(np.sum(masses))
    if req.frame == "center_of_mass":
        com_pos = np.sum(masses[:, None] * pos, axis=0) / total_mass_kg
        com_vel = np.sum(masses[:, None] * vel, axis=0) / total_mass_kg
        pos = pos - com_pos
        vel = vel - com_vel

    # Global conservation quantities
    lin_mom = np.sum(masses[:, None] * vel, axis=0)
    ang_mom = np.sum(np.cross(pos, masses[:, None] * vel), axis=0)
    kinetic_e = float(0.5 * np.sum(masses * np.sum(vel * vel, axis=1)))
    internal_e = float(np.sum(masses * u_int)) if u_int is not None else None

    # Use solver-saved gravitational potentials when present, else exact Numba-parallel softened potential
    if potentials is not None and len(potentials) == len(masses) and np.all(np.isfinite(potentials)):
        phi_all = potentials
    else:
        all_mask = np.ones(len(masses), dtype=bool)
        phi_all = _softened_potential_subset(pos, masses, all_mask, softening_m)
    potential_e = float(0.5 * np.sum(masses * phi_all))

    # Optional initial reference snapshot (snapshot_0000.hdf5) for full conservation ledger
    init_p_norm: float | None = None
    init_l_norm: float | None = None
    init_e_tot: float | None = None
    if initial_snapshot_path is not None and Path(initial_snapshot_path).exists():
        try:
            s0 = _read_snapshot_state(Path(initial_snapshot_path))
            m0 = s0["masses"]
            tot_m0 = float(np.sum(m0))
            if initial_mass_kg is None:
                initial_mass_kg = tot_m0
            p0 = s0["pos"]
            v0 = s0["vel"]
            if req.frame == "center_of_mass" and tot_m0 > 0:
                p0 = p0 - np.sum(m0[:, None] * p0, axis=0) / tot_m0
                v0 = v0 - np.sum(m0[:, None] * v0, axis=0) / tot_m0
            init_p_norm = float(np.linalg.norm(np.sum(m0[:, None] * v0, axis=0)))
            init_l_norm = float(np.linalg.norm(np.sum(np.cross(p0, m0[:, None] * v0), axis=0)))
            k0 = float(0.5 * np.sum(m0 * np.sum(v0 * v0, axis=1)))
            u0 = float(np.sum(m0 * s0["u_int"])) if s0["u_int"] is not None else None
            if s0["potentials"] is not None and len(s0["potentials"]) == len(m0):
                w0 = float(0.5 * np.sum(m0 * s0["potentials"]))
            else:
                soft0 = float(np.median(s0["h"])) if s0["h"] is not None else softening_m
                w0 = float(0.5 * np.sum(m0 * _softened_potential_subset(p0, m0, np.ones(len(m0), dtype=bool), soft0)))
            if u0 is not None:
                init_e_tot = k0 + u0 + w0
        except Exception:
            pass

    # Stage 1: Iterative multi-remnant gravitational binding finder (seeded on deepest potential!)
    assigned = np.zeros(len(masses), dtype=np.int32)  # 0 = unassigned, 1 = LR, 2 = SLR, 3 = FRAG_3, -1 = disk, -2 = fallback
    remnants_raw: list[dict[str, Any]] = []
    lr_bound_full_mask: np.ndarray | None = None
    max_remnants = 3

    for rem_idx in range(1, max_remnants + 1):
        unassigned_idx = np.flatnonzero(assigned == 0)
        if len(unassigned_idx) < req.min_remnant_particles:
            break

        # Seed at deepest gravitational potential well among unassigned particles (robust vs shock clumps)
        seed_local = int(np.argmin(phi_all[unassigned_idx]))
        seed_i = unassigned_idx[seed_local]

        dists = np.linalg.norm(pos[unassigned_idx] - pos[seed_i], axis=1)
        k_init = min(max(req.min_remnant_particles, 32), len(unassigned_idx))
        nearest_local = np.argpartition(dists, k_init - 1)[:k_init]
        bound_mask = np.zeros(len(masses), dtype=bool)
        bound_mask[unassigned_idx[nearest_local]] = True

        for _ in range(12):
            b_m = float(np.sum(masses[bound_mask]))
            if b_m <= 0.0:
                break
            v_com = np.sum(masses[bound_mask, None] * vel[bound_mask], axis=0) / b_m
            r_com = np.sum(masses[bound_mask, None] * pos[bound_mask], axis=0) / b_m

            if req.binding_algorithm == "point_mass_approx":
                r_dist = np.sqrt(np.sum((pos - r_com) ** 2, axis=1) + softening_m * softening_m)
                phi_rem = -G_SI * b_m / r_dist
            else:
                phi_rem = _softened_potential_subset(pos, masses, bound_mask, softening_m)

            ke_spec = 0.5 * np.sum((vel - v_com) ** 2, axis=1)
            new_bound = (assigned == 0) & ((ke_spec + phi_rem) < 0.0)
            new_m = float(np.sum(masses[new_bound]))
            if abs(new_m - b_m) / max(b_m, 1.0) < 1e-3:
                bound_mask = new_bound
                break
            bound_mask = new_bound

        n_bound = int(np.sum(bound_mask))
        if n_bound < req.min_remnant_particles:
            break

        assigned[bound_mask] = rem_idx
        if rem_idx == 1:
            lr_bound_full_mask = bound_mask.copy()

        rem_m = float(np.sum(masses[bound_mask]))
        rem_pos = (np.sum(masses[bound_mask, None] * pos[bound_mask], axis=0) / rem_m).tolist()
        rem_vel = (np.sum(masses[bound_mask, None] * vel[bound_mask], axis=0) / rem_m).tolist()
        fe, sil, wat = _classify_material_fractions(
            masses[bound_mask], mat_ids[bound_mask] if mat_ids is not None else None
        )
        tar_f, imp_f = _classify_body_origin(
            masses[bound_mask], body_ids[bound_mask] if body_ids is not None else None
        )
        remnants_raw.append(
            {
                "rem_idx": rem_idx,
                "mask": bound_mask,
                "mass_kg": rem_m,
                "mass_earth": rem_m / M_EARTH_KG,
                "pos_m": rem_pos,
                "vel_m_s": rem_vel,
                "n_particles": n_bound,
                "iron_fraction": fe,
                "silicate_fraction": sil,
                "water_fraction": wat,
                "target_origin_fraction": tar_f,
                "impactor_origin_fraction": imp_f,
            }
        )

    # Sort remnants by mass descending
    remnants_raw.sort(key=lambda r: r["mass_kg"], reverse=True)

    # Stage 2: Separate condensed Primary Planet (LR) from Bound Orbiting Disk & Fallback (B-04 fix!)
    disk_mask = np.zeros(len(masses), dtype=bool)
    fallback_mask = np.zeros(len(masses), dtype=bool)
    disk_metrics: dict[str, Any] = {}
    if remnants_raw:
        lr_entry = remnants_raw[0]
        planet_mask, disk_mask, fallback_mask, disk_metrics = _separate_planet_and_bound_disk(
            pos, vel, masses, densities, mat_ids, lr_entry["mask"]
        )
        if np.any(disk_mask) or np.any(fallback_mask):
            assigned[disk_mask] = -1
            assigned[fallback_mask] = -2
            p_m = float(np.sum(masses[planet_mask]))
            fe_p, sil_p, wat_p = _classify_material_fractions(
                masses[planet_mask], mat_ids[planet_mask] if mat_ids is not None else None
            )
            tar_p, imp_p = _classify_body_origin(
                masses[planet_mask], body_ids[planet_mask] if body_ids is not None else None
            )
            lr_entry["mask"] = planet_mask
            lr_entry["mass_kg"] = p_m
            lr_entry["mass_earth"] = p_m / M_EARTH_KG
            lr_entry["n_particles"] = int(np.sum(planet_mask))
            lr_entry["pos_m"] = (np.sum(masses[planet_mask, None] * pos[planet_mask], axis=0) / p_m).tolist()
            lr_entry["vel_m_s"] = (np.sum(masses[planet_mask, None] * vel[planet_mask], axis=0) / p_m).tolist()
            lr_entry["iron_fraction"] = fe_p
            lr_entry["silicate_fraction"] = sil_p
            lr_entry["water_fraction"] = wat_p
            lr_entry["target_origin_fraction"] = tar_p
            lr_entry["impactor_origin_fraction"] = imp_p

    remnants: list[RemnantResult] = []
    labels = [("LR", "Largest Remnant"), ("SLR", "Second-Largest Remnant"), ("FRAG_3", "Third Remnant")]
    for idx, r in enumerate(remnants_raw):
        rid, rlabel = labels[idx] if idx < len(labels) else (f"FRAG_{idx + 1}", f"Fragment {idx + 1}")
        est_r = (
            float(disk_metrics["planet_radius_m"])
            if idx == 0 and "planet_radius_m" in disk_metrics
            else estimate_rocky_radius_m(
                max(r["mass_earth"], 1e-5),
                iron_fraction=r["iron_fraction"] if r["iron_fraction"] is not None else 0.30,
                water_fraction=r["water_fraction"] or 0.0,
            )
        )
        remnants.append(
            RemnantResult(
                remnant_id=rid,
                label=rlabel,
                mass=Quantity(
                    value=round(r["mass_earth"], 6),
                    unit="M_earth",
                    derivation=f"sph_binding:{req.binding_algorithm}",
                ),
                estimated_radius=Quantity(value=est_r, unit="m", derivation="sph_condensed_radius"),
                iron_mass_fraction=r["iron_fraction"],
                silicate_mass_fraction=r["silicate_fraction"],
                water_mass_fraction=r["water_fraction"],
                position_m=r["pos_m"],
                velocity_m_s=r["vel_m_s"],
                particle_count=r["n_particles"],
                target_origin_fraction=r["target_origin_fraction"],
                impactor_origin_fraction=r["impactor_origin_fraction"],
            )
        )

    # Full debris accounting: bound orbiting disk + bound fallback + escaping unbound ejecta
    unbound_mask = assigned == 0
    disk_kg = float(np.sum(masses[disk_mask]))
    fallback_kg = float(np.sum(masses[fallback_mask]))
    unbound_kg = float(np.sum(masses[unbound_mask]))
    # Check if any unassigned particles are still bound to LR (e.g., if < min_remnant_particles)
    if np.any(unbound_mask) and remnants_raw:
        lr = remnants_raw[0]
        r_d = np.linalg.norm(pos[unbound_mask] - np.asarray(lr["pos_m"]), axis=1)
        v_d = np.linalg.norm(vel[unbound_mask] - np.asarray(lr["vel_m_s"]), axis=1)
        eps_d = 0.5 * (v_d**2) - G_SI * lr["mass_kg"] / np.maximum(r_d, softening_m)
        extra_bound = float(np.sum(masses[unbound_mask][eps_d < 0.0]))
        fallback_kg += extra_bound
        unbound_kg = max(0.0, unbound_kg - extra_bound)

    bound_debris_kg = disk_kg + fallback_kg
    debris_total_kg = bound_debris_kg + unbound_kg
    all_debris_mask = disk_mask | fallback_mask | unbound_mask
    d_fe, _, d_wat = _classify_material_fractions(
        masses[disk_mask if np.any(disk_mask) else all_debris_mask],
        mat_ids[disk_mask if np.any(disk_mask) else all_debris_mask] if mat_ids is not None else None,
    )
    d_tar_f, d_imp_f = _classify_body_origin(
        masses[disk_mask if np.any(disk_mask) else all_debris_mask],
        body_ids[disk_mask if np.any(disk_mask) else all_debris_mask] if body_ids is not None else None,
    )

    roche_ext_kg = float(disk_metrics.get("roche_exterior_mass_kg", 0.0))
    l_disk = disk_metrics.get("disk_angular_momentum_kg_m2_s")
    m_moon_ics = disk_metrics.get("ida_canup_stewart_moon_mass_earth")

    # Thermodynamic phase fractions (solid / partial_melt / liquid_melt / vapor / supercritical)
    phase_fracs: dict[str, float] | None = None
    phase_mask = disk_mask if np.any(disk_mask) else np.ones(len(masses), dtype=bool)
    if state["temperatures"] is not None and densities is not None:
        phase_fracs = classify_particle_phases(
            masses[phase_mask],
            densities[phase_mask],
            state["temperatures"][phase_mask],
            state["pressures"][phase_mask] if state["pressures"] is not None else None,
            mat_ids[phase_mask] if mat_ids is not None else None,
        )

    disk_note = (
        f"Separated via orbital periapsis/circularized radius around condensed LR "
        f"(R_P={disk_metrics.get('planet_radius_m', 0.0)/1e3:.0f} km, "
        f"a_Roche={disk_metrics.get('roche_limit_m', 0.0)/1e3:.0f} km): "
        f"orbiting disk={disk_kg/M_EARTH_KG:.5f} M_e (Roche-exterior={roche_ext_kg/M_EARTH_KG:.5f} M_e), "
        f"fallback={fallback_kg/M_EARTH_KG:.5f} M_e, escaping={unbound_kg/M_EARTH_KG:.5f} M_e."
    )
    if m_moon_ics is not None and m_moon_ics > 0:
        disk_note += (
            f" Analytical Ida–Canup–Stewart scaling upper bound ~{m_moon_ics:.4f} M_e "
            "(analytic estimate only; N-body accretion verification required before claiming satellite formation)."
        )

    debris = DebrisResult(
        total_mass=Quantity(value=round(debris_total_kg / M_EARTH_KG, 6), unit="M_earth"),
        bound_mass=Quantity(value=round(bound_debris_kg / M_EARTH_KG, 6), unit="M_earth"),
        disk_mass=Quantity(value=round(disk_kg / M_EARTH_KG, 6), unit="M_earth"),
        fallback_mass=Quantity(value=round(fallback_kg / M_EARTH_KG, 6), unit="M_earth"),
        roche_exterior_mass=Quantity(value=round(roche_ext_kg / M_EARTH_KG, 6), unit="M_earth"),
        unbound_escaping_mass=Quantity(value=round(unbound_kg / M_EARTH_KG, 6), unit="M_earth"),
        iron_mass_fraction=d_fe,
        water_mass_fraction=d_wat,
        target_origin_fraction=d_tar_f,
        impactor_origin_fraction=d_imp_f,
        disk_angular_momentum_kg_m2_s=round(float(l_disk), 3) if l_disk else None,
        ida_canup_stewart_moon_mass_earth=m_moon_ics,
        phase_fractions=phase_fracs,
        disk_candidate=disk_kg > 0.002 * total_mass_kg,
        disk_note=disk_note,
    )

    # Regime classification from particle state
    if len(remnants) == 0:
        regime = "Supercatastrophic Disruption"
    elif len(remnants) >= 2 and remnants[1].mass.value > 0.05 * (total_mass_kg / M_EARTH_KG):
        regime = "Hit-and-Run"
    elif remnants[0].mass.value >= 0.90 * (total_mass_kg / M_EARTH_KG):
        regime = "Merger / Accretion"
    elif remnants[0].mass.value >= 0.50 * (total_mass_kg / M_EARTH_KG):
        regime = "Erosion"
    else:
        regime = "Catastrophic Disruption"

    diagnostics, unavailable = compute_sph_conservation_diagnostics(
        initial_mass_kg=initial_mass_kg,
        final_mass_kg=total_mass_kg,
        initial_momentum_norm=init_p_norm,
        final_momentum_norm=float(np.linalg.norm(lin_mom)),
        initial_ang_mom_norm=init_l_norm,
        final_ang_mom_norm=float(np.linalg.norm(ang_mom)),
        kinetic_energy_j=kinetic_e,
        internal_energy_j=internal_e,
        potential_energy_j=potential_e,
        frame=req.frame,
        requested_mass_kg=requested_mass_kg,
        initial_total_energy_j=init_e_tot,
    )

    result = normalize_sph_postprocessed_result(
        collision_regime=regime,
        remnants=remnants,
        debris=debris,
        diagnostics=diagnostics,
        unavailable_fields=unavailable,
        provenance={
            "snapshot_path": str(path),
            "binding_algorithm": req.binding_algorithm,
            "min_remnant_particles": req.min_remnant_particles,
            "softening_length_m": round(softening_m, 1),
            "total_particles": int(len(masses)),
            "used_saved_potentials": bool(potentials is not None),
        },
        analysis_time_s=snap_time,
        frame=req.frame,
    )

    max_viz = 4000
    step = max(1, len(masses) // max_viz)
    particle_preview = {
        "total_particles": int(len(masses)),
        "displayed_particles": int(len(masses[::step])),
        "positions_m": pos[::step].tolist(),
        "material_ids": (
            mat_ids[::step].tolist() if mat_ids is not None else [101] * len(masses[::step])
        ),
        "remnant_labels": assigned[::step].tolist(),
        "time_s": snap_time,
    }
    return result, particle_preview
