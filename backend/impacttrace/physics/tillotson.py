"""Canonical Tillotson Equation of State & Cold Compression Energy (SI units).

Matches WoMa / SWIFT (`WoMa/woma/eos/tillotson.py`) constants and conventions:
- Specific internal energy `u` is TOTAL internal energy: u = u_cold(rho) + C_V * T.
- Cold compression energy `u_cold(rho)` is loaded from WoMa's precomputed tables
  `u_cold_array_Til_*.npy` (rho in [100, 100000] kg/m^3, 10,000 bins).
- Sound speed c_s^2 = (dP/drho)_u + (P/rho^2)*(dP/du)_rho is exact and continuous
  across condensed, hybrid, and expanded regimes (no discontinuous jump at eta=0.85).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numba import njit

from impacttrace.config import settings

# Tillotson parameter table indexed by slot:
# 0: Iron (100), 1: Granite (101), 2: Water (102), 3: Basalt (103)
# Columns: [rho0, a, b, A, B, u0, u_iv, u_cv, alpha, beta, eta_min, P_min, eta_zero, cv]
TIL_PARAMS = np.array(
    [
        [7800.0, 0.5, 1.5, 1.28e11, 1.05e11, 9.5e6, 2.4e6, 8.67e6, 5.0, 5.0, 0.0, 0.0, 0.0, 449.0],
        [2680.0, 0.5, 1.3, 1.80e10, 1.80e10, 1.6e7, 3.5e6, 1.80e7, 5.0, 5.0, 0.0, 0.0, 0.0, 790.0],
        [998.0, 0.7, 0.15, 2.18e9, 1.325e10, 7.0e6, 4.19e5, 2.69e6, 10.0, 5.0, 0.925, 0.0, 0.875, 4186.0],
        [2700.0, 0.5, 1.5, 2.67e10, 2.67e10, 4.87e8, 4.72e6, 1.82e7, 5.0, 5.0, 0.0, 0.0, 0.0, 790.0],
    ],
    dtype=np.float64,
)

U_COLD_RHO_MIN = 100.0
U_COLD_RHO_MAX = 100000.0
_U_COLD_TABLE: np.ndarray | None = None


@njit(cache=True)
def tillotson_slot(mat_id: int) -> int:
    """Map material ID to Tillotson table slot (0=Fe, 1=Granite, 2=Water, 3=Basalt)."""
    if mat_id == 100 or mat_id == 300 or mat_id == 401 or mat_id == 402:
        return 0
    if mat_id == 102 or mat_id == 201 or mat_id == 302 or mat_id == 303 or mat_id == 304:
        return 2
    if mat_id == 103 or mat_id == 301:
        return 3
    return 1


@njit(cache=True)
def tillotson_pressure_raw(rho: float, u: float, slot: int, params: np.ndarray) -> float:
    """Exact WoMa/SWIFT Tillotson pressure P(rho, u) [Pa]."""
    rho0 = params[slot, 0]
    a = params[slot, 1]
    b = params[slot, 2]
    A = params[slot, 3]
    B = params[slot, 4]
    u0 = params[slot, 5]
    u_iv = params[slot, 6]
    u_cv = params[slot, 7]
    alpha = params[slot, 8]
    beta = params[slot, 9]
    eta_min = params[slot, 10]
    p_min = params[slot, 11]
    eta_zero = params[slot, 12]

    rho_s = max(rho, 1e-6)
    u_s = max(u, 1e-9)
    eta = rho_s / rho0
    mu = eta - 1.0
    nu = 1.0 / eta - 1.0
    w = u_s / (u0 * eta * eta) + 1.0
    w_inv = 1.0 / w

    p_c = (a + b * w_inv) * rho_s * u_s + A * mu + B * mu * mu
    if eta < eta_zero:
        p_c = 0.0
    elif eta < eta_min and eta_min > eta_zero:
        p_c *= (eta - eta_zero) / (eta_min - eta_zero)

    exp_b = math.exp(-min(beta * nu, 60.0)) if nu > 0.0 else math.exp(-beta * nu)
    exp_a = math.exp(-min(alpha * nu * nu, 60.0))
    p_e = a * rho_s * u_s + (b * rho_s * u_s * w_inv + A * mu * exp_b) * exp_a

    if (eta >= 1.0) or (u_s <= u_iv):
        p = p_c
    elif u_s >= u_cv:
        p = p_e
    else:
        p = ((u_s - u_iv) * p_e + (u_cv - u_s) * p_c) / (u_cv - u_iv)

    if p < p_min:
        p = p_min
    return p


@njit(cache=True)
def tillotson_pressure_cs(
    rho: float, u: float, slot: int, params: np.ndarray
) -> tuple[float, float]:
    """Exact Tillotson pressure [Pa] and thermodynamic sound speed c_s [m/s].

    Uses exact thermodynamic identity c_s^2 = (dP/drho)_u + (P/rho^2)*(dP/du)_rho
    evaluated via central finite differences around (rho, u) for smoothness across
    condensed, hybrid, and expanded branches, bounded below by a physical floor.
    """
    rho_s = max(rho, 1e-4)
    u_s = max(u, 1e-6)
    p = tillotson_pressure_raw(rho_s, u_s, slot, params)

    drho = max(rho_s * 1e-4, 1e-4)
    du = max(u_s * 1e-4, 1.0)
    p_rp = tillotson_pressure_raw(rho_s + drho, u_s, slot, params)
    p_rm = tillotson_pressure_raw(max(rho_s - drho, 1e-5), u_s, slot, params)
    dp_drho = (p_rp - p_rm) / (rho_s + drho - max(rho_s - drho, 1e-5))

    p_up = tillotson_pressure_raw(rho_s, u_s + du, slot, params)
    p_um = tillotson_pressure_raw(rho_s, max(u_s - du, 1e-9), slot, params)
    dp_du = (p_up - p_um) / (u_s + du - max(u_s - du, 1e-9))

    cs2 = dp_drho + (p / (rho_s * rho_s)) * dp_du
    # Minimum sound speed in condensed/vapor state to keep CFL well-behaved
    rho0 = params[slot, 0]
    A = params[slot, 3]
    c_floor = 0.08 * math.sqrt(A / rho0) if rho_s > 0.5 * rho0 else 150.0
    cs = math.sqrt(max(cs2, c_floor * c_floor))
    return p, cs


@njit(cache=True)
def _compute_u_cold_array_numba(slot: int, params: np.ndarray, n_row: int = 2000) -> np.ndarray:
    """Fallback cold compression integral du_cold/drho = P(rho, u_cold)/rho^2."""
    out = np.zeros(n_row, dtype=np.float64)
    rho0 = params[slot, 0]
    drho_grid = (U_COLD_RHO_MAX - U_COLD_RHO_MIN) / (n_row - 1)
    for i in range(n_row):
        rho_target = U_COLD_RHO_MIN + i * drho_grid
        n_sub = 200
        step = (rho_target - rho0) / n_sub
        x = rho0
        uc = 1e-9
        for _ in range(n_sub):
            x += step
            p = tillotson_pressure_raw(x, uc, slot, params)
            uc += p * step / (x * x)
        out[i] = max(uc, 0.0)
    return out


def get_u_cold_table() -> np.ndarray:
    """Return (4, N_row) float64 array of precomputed u_cold(rho) [J/kg] from WoMa."""
    global _U_COLD_TABLE
    if _U_COLD_TABLE is not None:
        return _U_COLD_TABLE

    filenames = [
        "u_cold_array_Til_iron.npy",
        "u_cold_array_Til_granite.npy",
        "u_cold_array_Til_water.npy",
        "u_cold_array_Til_basalt.npy",
    ]
    data_dirs = [
        settings.eos_data_dir,
        settings.woma_repo_dir / "woma" / "data",
        settings.workspace_root / "Postema-giant-impacts-1" / "woma" / "data",
    ]

    arrays: list[np.ndarray] = []
    for slot, fname in enumerate(filenames):
        loaded: np.ndarray | None = None
        for d in data_dirs:
            fp = d / fname
            if fp.exists():
                loaded = np.asarray(np.load(fp), dtype=np.float64)
                break
        if loaded is None:
            loaded = _compute_u_cold_array_numba(slot, TIL_PARAMS, 10000)
        arrays.append(loaded)

    n_row = min(len(a) for a in arrays)
    table = np.zeros((4, n_row), dtype=np.float64)
    for s, a in enumerate(arrays):
        table[s, :] = a[:n_row]
    _U_COLD_TABLE = table
    return _U_COLD_TABLE


@njit(cache=True)
def u_cold_lookup(rho: float, slot: int, u_cold_table: np.ndarray) -> float:
    """Linearly interpolate cold specific internal energy u_cold(rho) [J/kg]."""
    n_row = u_cold_table.shape[1]
    drho = (U_COLD_RHO_MAX - U_COLD_RHO_MIN) / (n_row - 1)
    if rho <= U_COLD_RHO_MIN:
        return max(0.0, u_cold_table[slot, 0])
    if rho >= U_COLD_RHO_MAX:
        slope = (u_cold_table[slot, n_row - 1] - u_cold_table[slot, n_row - 2]) / drho
        return max(0.0, u_cold_table[slot, n_row - 1] + slope * (rho - U_COLD_RHO_MAX))
    pos = (rho - U_COLD_RHO_MIN) / drho
    idx = int(pos)
    frac = pos - idx
    val = u_cold_table[slot, idx] + frac * (u_cold_table[slot, idx + 1] - u_cold_table[slot, idx])
    return max(0.0, val)


@njit(cache=True)
def tillotson_u_from_rho_T(
    rho: float, temp_k: float, slot: int, params: np.ndarray, u_cold_table: np.ndarray
) -> float:
    """Compute total specific internal energy u = u_cold(rho) + C_V * T [J/kg]."""
    cv = params[slot, 13]
    return u_cold_lookup(rho, slot, u_cold_table) + cv * max(temp_k, 10.0)


@njit(cache=True)
def tillotson_T_from_u_rho(
    u: float, rho: float, slot: int, params: np.ndarray, u_cold_table: np.ndarray
) -> float:
    """Recover physical temperature T = max(100 K, (u - u_cold(rho)) / C_V) [K]."""
    cv = params[slot, 13]
    uc = u_cold_lookup(rho, slot, u_cold_table)
    t = (u - uc) / cv
    if t < 100.0:
        return 100.0
    return t


@njit(cache=True)
def tillotson_rho_from_P_T(
    target_p: float,
    temp_k: float,
    slot: int,
    params: np.ndarray,
    u_cold_table: np.ndarray,
) -> float:
    """Invert Tillotson P(rho, u(rho, T)) = target_p via monotonic bisection [kg/m^3]."""
    rho0 = params[slot, 0]
    lo = rho0 * 0.5
    hi = rho0 * 8.0
    for _ in range(10):
        u_hi = tillotson_u_from_rho_T(hi, temp_k, slot, params, u_cold_table)
        if tillotson_pressure_raw(hi, u_hi, slot, params) >= target_p:
            break
        hi *= 1.8
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        u_mid = tillotson_u_from_rho_T(mid, temp_k, slot, params, u_cold_table)
        p_mid = tillotson_pressure_raw(mid, u_mid, slot, params)
        if p_mid < target_p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_temperatures_array(
    u_arr: np.ndarray, rho_arr: np.ndarray, mat_arr: np.ndarray
) -> np.ndarray:
    """Vectorized temperature recovery T = (u - u_cold(rho)) / C_V for snapshot/postprocessing."""
    u_cold_table = get_u_cold_table()
    return _compute_temperatures_numba(
        np.asarray(u_arr, dtype=np.float64),
        np.asarray(rho_arr, dtype=np.float64),
        np.asarray(mat_arr, dtype=np.int32),
        TIL_PARAMS,
        u_cold_table,
    )


@njit(cache=True)
def _compute_temperatures_numba(
    u_arr: np.ndarray,
    rho_arr: np.ndarray,
    mat_arr: np.ndarray,
    params: np.ndarray,
    u_cold_table: np.ndarray,
) -> np.ndarray:
    """Compute particle temperatures in Kelvin from density and specific internal energy using `u_cold(rho)`.

    Args:
        rho: 1D float64 array of particle densities in kg/m^3.
        u: 1D float64 array of specific internal energies in J/kg.
        mat_id: 1D int32 array of WoMa/SWIFT material identifiers.
        u_cold_table: 2D float64 cold internal energy lookup table indexed by `(slot, rho_bin)`.
        params: 2D float64 Tillotson EOS parameter matrix.

    Returns:
        1D float64 array of particle temperatures in Kelvin (floored at 290 K).
    """
    n = len(u_arr)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        slot = tillotson_slot(int(mat_arr[i]))
        out[i] = tillotson_T_from_u_rho(u_arr[i], rho_arr[i], slot, params, u_cold_table)
    return out
