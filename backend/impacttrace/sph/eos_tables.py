"""True Tabulated M-ANEOS and AQUA Equation of State Engine for SPH Solver v2.

Reads authentic WoMa / Postema-giant-impacts-1 SESAME-format EOS tables:
- 400: ANEOS_forsterite_S19.txt (Stewart et al. 2019)
- 401: ANEOS_iron_S20.txt (Stewart 2020)
- 402: ANEOS_Fe85Si15_S20.txt (Stewart 2020)
- 403: ANEOS_pyrolite_S22.txt (Stewart 2022, from Postema-giant-impacts-1)
- 304: AQUA_H20.txt (Haldemann et al. 2020)

Caches parsed binary grids as `.npz` in `ImpactTrace/data/eos_cache/` so subsequent
loads take < 20 ms instead of re-parsing 40–87 MB ASCII tables.
Evaluates (rho, u) -> (P, c_s, T, entropy) via fast Numba binary search in T + bilinear
interpolation, NEVER silently downgrading ANEOS materials to Tillotson.
"""

from __future__ import annotations

import gzip
import math
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

from impacttrace.config import settings
from impacttrace.logging_config import get_logger

logger = get_logger("sph.eos_tables")

TABULATED_EOS_FILES: dict[int, tuple[str, str]] = {
    400: ("ANEOS_forsterite", "ANEOS_forsterite_S19.txt"),
    401: ("ANEOS_iron", "ANEOS_iron_S20.txt"),
    402: ("ANEOS_Fe85Si15", "ANEOS_Fe85Si15_S20.txt"),
    403: ("ANEOS_pyrolite_S22", "ANEOS_pyrolite_S22.txt"),
    304: ("AQUA", "AQUA_H20.txt"),
}

_LOADED_TABLES: dict[int, dict[str, np.ndarray]] = {}


def _find_eos_txt(filename: str) -> Path | None:
    """Locate a tabulated M-ANEOS or AQUA EOS file (`.txt` or compressed `.txt.gz`) inside bundled data.

    Args:
        filename: Canonical table filename such as `ANEOS_forsterite_S19.txt`.

    Returns:
        Matching `Path` if found, else `None`.
    """
    candidates = [
        settings.eos_data_dir / filename,
        settings.eos_data_dir / f"{filename}.gz",
        settings.woma_repo_dir / "woma" / "data" / filename,
        settings.workspace_root / "Postema-giant-impacts-1" / "woma" / "data" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _parse_woma_sesame_txt(txt_path: Path) -> dict[str, np.ndarray]:
    """Parse WoMa/SWIFT ASCII EOS table (plain .txt or compressed .txt.gz)."""
    opener = gzip.open if txt_path.suffix == ".gz" else open
    with opener(txt_path, "rt", encoding="utf-8") as f:
        line = f.readline()
        while line.startswith("#") or not line.strip():
            line = f.readline()
        # line is version_date
        dims_line = f.readline().strip().split()
        n_rho, n_t = int(dims_line[0]), int(dims_line[1])
        rho_arr = np.fromstring(f.readline(), sep=" ", dtype=np.float64)
        t_arr = np.fromstring(f.readline(), sep=" ", dtype=np.float64)
        # Remaining rows: n_t * n_rho rows of 4 floats (u, P, c, s)
        body = np.fromstring(f.read(), sep=" ", dtype=np.float64)

    n_cols = 4
    n_expected = n_t * n_rho * n_cols
    if body.size < n_expected:
        # Some tables omit entropy (3 cols) or include extra columns
        n_cols = body.size // (n_t * n_rho)
    grid = body[: n_t * n_rho * n_cols].reshape((n_t, n_rho, n_cols))

    # Store as (n_rho, n_t) contiguous arrays for fast T-search at fixed rho!
    u_2d = np.ascontiguousarray(grid[:, :, 0].T, dtype=np.float64)
    p_2d = np.ascontiguousarray(grid[:, :, 1].T, dtype=np.float64)
    c_2d = np.ascontiguousarray(grid[:, :, 2].T, dtype=np.float64)
    s_2d = (
        np.ascontiguousarray(grid[:, :, 3].T, dtype=np.float64)
        if n_cols >= 4
        else np.zeros_like(u_2d)
    )
    return {
        "rho": np.ascontiguousarray(rho_arr[:n_rho], dtype=np.float64),
        "T": np.ascontiguousarray(t_arr[:n_t], dtype=np.float64),
        "u": u_2d,
        "P": p_2d,
        "c": c_2d,
        "s": s_2d,
    }


def load_tabulated_eos(mat_id: int) -> dict[str, np.ndarray] | None:
    """Load (with fast binary .npz cache) a tabulated ANEOS/AQUA EOS by WoMa mat_id."""
    if mat_id in _LOADED_TABLES:
        return _LOADED_TABLES[mat_id]
    if mat_id not in TABULATED_EOS_FILES:
        return None

    name, fname = TABULATED_EOS_FILES[mat_id]
    cache_dir = settings.data_dir / "eos_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{name}_{mat_id}.npz"

    if cache_path.exists():
        try:
            npz = np.load(cache_path)
            tbl = {k: np.ascontiguousarray(npz[k], dtype=np.float64) for k in ("rho", "T", "u", "P", "c", "s")}
            _LOADED_TABLES[mat_id] = tbl
            return tbl
        except Exception:
            pass

    txt_path = _find_eos_txt(fname)
    if txt_path is None:
        return None

    logger.info(f"Parsing authentic EOS table {txt_path.name} -> binary cache {cache_path.name}")
    tbl = _parse_woma_sesame_txt(txt_path)
    try:
        np.savez(cache_path, **tbl)
    except Exception:
        pass
    _LOADED_TABLES[mat_id] = tbl
    return tbl


@njit(cache=True)
def _searchsorted_1d(arr: np.ndarray, val: float) -> tuple[int, float]:
    """Numba-compiled binary search locating the bracketing interval index in a monotonic 1D array.

    Args:
        arr: Monotonically increasing 1D float64 grid array.
        val: Query scalar.

    Returns:
        Lower bracket index clamped to `[0, len(arr) - 2]`.
    """
    n = len(arr)
    if val <= arr[0]:
        return 0, 0.0
    if val >= arr[n - 1]:
        return n - 2, 1.0
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if arr[mid] <= val:
            lo = mid
        else:
            hi = mid
    denom = arr[lo + 1] - arr[lo]
    frac = (val - arr[lo]) / denom if denom > 0.0 else 0.0
    return lo, frac


@njit(cache=True)
def eval_tabulated_eos_point(
    rho_val: float,
    u_val: float,
    rho_ax: np.ndarray,
    t_ax: np.ndarray,
    u_2d: np.ndarray,
    p_2d: np.ndarray,
    c_2d: np.ndarray,
    s_2d: np.ndarray,
) -> tuple[float, float, float, float]:
    """Invert (rho, u) -> (P [Pa], c_s [m/s], T [K], s [J/K/kg]) on a tabulated ANEOS/AQUA grid."""
    ir, fr = _searchsorted_1d(rho_ax, rho_val)
    n_t = len(t_ax)

    # Binary search in T along interpolated u(rho, T) column
    lo = 0
    hi = n_t - 1
    u_lo = (1.0 - fr) * u_2d[ir, 0] + fr * u_2d[ir + 1, 0]
    u_hi = (1.0 - fr) * u_2d[ir, hi] + fr * u_2d[ir + 1, hi]

    if u_val <= u_lo:
        it = 0
        ft = 0.0
    elif u_val >= u_hi:
        it = n_t - 2
        ft = 1.0
    else:
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            u_mid = (1.0 - fr) * u_2d[ir, mid] + fr * u_2d[ir + 1, mid]
            if u_mid <= u_val:
                lo = mid
            else:
                hi = mid
        u0 = (1.0 - fr) * u_2d[ir, lo] + fr * u_2d[ir + 1, lo]
        u1 = (1.0 - fr) * u_2d[ir, lo + 1] + fr * u_2d[ir + 1, lo + 1]
        denom = u1 - u0
        ft = (u_val - u0) / denom if denom > 1e-12 else 0.0
        ft = min(1.0, max(0.0, ft))
        it = lo

    # Bilinear interpolation of P, c_s, s, and T
    w00 = (1.0 - fr) * (1.0 - ft)
    w10 = fr * (1.0 - ft)
    w01 = (1.0 - fr) * ft
    w11 = fr * ft

    p = w00 * p_2d[ir, it] + w10 * p_2d[ir + 1, it] + w01 * p_2d[ir, it + 1] + w11 * p_2d[ir + 1, it + 1]
    c = w00 * c_2d[ir, it] + w10 * c_2d[ir + 1, it] + w01 * c_2d[ir, it + 1] + w11 * c_2d[ir + 1, it + 1]
    s = w00 * s_2d[ir, it] + w10 * s_2d[ir + 1, it] + w01 * s_2d[ir, it + 1] + w11 * s_2d[ir + 1, it + 1]
    t = (1.0 - ft) * t_ax[it] + ft * t_ax[it + 1]

    if p < 0.0 or not math.isfinite(p):
        p = 0.0
    if c < 150.0 or not math.isfinite(c):
        c = 150.0
    if c > 4.5e4:
        c = 4.5e4
    if t < 50.0 or not math.isfinite(t):
        t = 50.0
    return p, c, t, s


@njit(cache=True)
def eval_tabulated_eos_batch(
    indices: np.ndarray,
    rho: np.ndarray,
    u: np.ndarray,
    pressure: np.ndarray,
    cs: np.ndarray,
    temp_k: np.ndarray,
    entropy: np.ndarray,
    rho_ax: np.ndarray,
    t_ax: np.ndarray,
    u_2d: np.ndarray,
    p_2d: np.ndarray,
    c_2d: np.ndarray,
    s_2d: np.ndarray,
) -> None:
    """Evaluate tabulated ANEOS/AQUA EOS in-place for all particles matching a material ID."""
    for k in range(len(indices)):
        i = indices[k]
        p, c, t, s = eval_tabulated_eos_point(
            rho[i], u[i], rho_ax, t_ax, u_2d, p_2d, c_2d, s_2d
        )
        pressure[i] = p
        cs[i] = c
        temp_k[i] = t
        entropy[i] = s


def has_tabulated_eos(mat_id: int) -> bool:
    """Check whether a bundled M-ANEOS or AQUA table exists for a given WoMa/SWIFT material ID.

    Args:
        mat_id: Integer material identifier (e.g., `400` for ANEOS forsterite, `304` for AQUA H2O).

    Returns:
        True if the corresponding EOS table is available on disk.
    """
    return mat_id in TABULATED_EOS_FILES and _find_eos_txt(TABULATED_EOS_FILES[mat_id][1]) is not None
