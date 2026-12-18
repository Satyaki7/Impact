"""Thermodynamic Phase Analysis (Solid / Partial Melt / Liquid / Vapor / Supercritical).

Inspired by `planit-1/planit/eos/aneostable.py:calc_phase` and
`Postema-giant-impacts-1/melt_read.py`, classifying planetary SPH particle states
(T, P, rho, material_id) into physically meaningful thermodynamic phase fractions
that always sum strictly to 1.0.
"""

from __future__ import annotations

import numpy as np


_IRON_IDS = {100, 300, 401, 402}
_WATER_IDS = {102, 201, 302, 303, 304}


def classify_particle_phases(
    masses: np.ndarray,
    rho: np.ndarray,
    temp_k: np.ndarray,
    pressure_pa: np.ndarray | None,
    mat_ids: np.ndarray | None,
) -> dict[str, float]:
    """Compute mass-weighted thermodynamic phase fractions across a set of SPH particles.

    Uses pressure-dependent silicate/iron solidus, liquidus, and critical-point curves
    (Stewart et al. 2019/2020/2022 M-ANEOS & Simon-Glatzel melt curves):
    - Silicate (forsterite/pyrolite/granite): T_sol(P) ~ 1650 + 28*(P_GPa)^0.7 K,
      T_liq(P) ~ 2160 + 35*(P_GPa)^0.7 K, T_crit ~ 5200 K, rho_crit ~ 520 kg/m^3.
    - Iron: T_sol(P) ~ 1811 + 22*(P_GPa)^0.7 K, T_liq ~ T_sol + 180 K,
      T_crit ~ 9250 K, rho_crit ~ 2000 kg/m^3.
    - Water: T_melt ~ 273 K, T_crit = 647 K, P_crit = 22.06 MPa, rho_crit = 322 kg/m^3.

    Returns dict of mass fractions summing to 1.0:
      {"solid", "partial_melt", "liquid_melt", "vapor_mixed", "supercritical"}
    """
    n = len(masses)
    tot_m = float(np.sum(masses))
    if n == 0 or tot_m <= 0.0:
        return {
            "solid": 0.0,
            "partial_melt": 0.0,
            "liquid_melt": 0.0,
            "vapor_mixed": 0.0,
            "supercritical": 0.0,
        }

    p_gpa = (
        np.maximum(pressure_pa, 0.0) * 1.0e-9
        if pressure_pa is not None
        else np.zeros(n, dtype=np.float64)
    )
    t = np.asarray(temp_k, dtype=np.float64)
    r = np.asarray(rho, dtype=np.float64)
    mats = mat_ids if mat_ids is not None else np.full(n, 101, dtype=np.int32)

    is_fe = np.isin(mats, list(_IRON_IDS))
    is_w = np.isin(mats, list(_WATER_IDS))

    # Material-specific solidus, liquidus, and critical thresholds
    t_sol = np.where(
        is_w,
        273.0,
        np.where(is_fe, 1811.0 + 22.0 * np.power(p_gpa, 0.7), 1650.0 + 28.0 * np.power(p_gpa, 0.7)),
    )
    t_liq = np.where(
        is_w,
        275.0,
        np.where(is_fe, t_sol + 180.0, 2160.0 + 35.0 * np.power(p_gpa, 0.7)),
    )
    t_crit = np.where(is_w, 647.0, np.where(is_fe, 9250.0, 5200.0))
    p_crit_gpa = np.where(is_w, 0.02206, np.where(is_fe, 0.90, 0.19))
    rho_vap_thresh = np.where(is_w, 322.0, np.where(is_fe, 2000.0, 1200.0))

    # Exclusive classification masks
    supercrit = (t >= t_crit) & (p_gpa >= p_crit_gpa)
    vapor = (~supercrit) & ((t >= t_crit) | ((r < rho_vap_thresh) & (t >= t_liq)))
    liquid = (~supercrit) & (~vapor) & (t >= t_liq)
    partial = (~supercrit) & (~vapor) & (~liquid) & (t >= t_sol)
    solid = ~(supercrit | vapor | liquid | partial)

    out = {
        "solid": float(np.sum(masses[solid])) / tot_m,
        "partial_melt": float(np.sum(masses[partial])) / tot_m,
        "liquid_melt": float(np.sum(masses[liquid])) / tot_m,
        "vapor_mixed": float(np.sum(masses[vapor])) / tot_m,
        "supercritical": float(np.sum(masses[supercrit])) / tot_m,
    }
    # Normalize exact sum = 1.0
    s = sum(out.values())
    if s > 0.0:
        out = {k: round(v / s, 5) for k, v in out.items()}
    return out
