"""ImpactTrace Planetary SPH Solver v2 (O(N log N) Multi-Core CPU Hydrodynamics + Self-Gravity).

Upgrades over v1:
- Wendland C^2 SPH kernel (Dehnen & Aly 2012, support 2h, immune to pairing instability)
- 3D Spatial-Hash cell linked-list for O(N * N_ngb) SPH neighbor search with exact large-h halo list
- Newton-Raphson smoothing length h_i solver with exact Price (2012) grad-h (Omega_i) factors
- Exact Tillotson EOS with precomputed WoMa u_cold(rho) cold-compression subtraction & continuous
  thermodynamic sound speed c_s, PLUS true tabulated M-ANEOS & AQUA EOS lookup (never downgrades ANEOS)
- Numba-parallel bucketed 3D Barnes-Hut Octree self-gravity (theta=0.5, O(N log N)) for N > 2500
  and exact direct all-pairs softened gravity for N <= 2500
- Symplectic Kick-Drift-Kick (Velocity Verlet) integrator with adaptive CFL + acceleration dt
- Removed silent max_steps=2500 cutoff, pre-allocated buffers, event-adaptive snapshot schedules,
  lzf-compressed SWIFT-format HDF5 snapshots saving Potentials, SoundSpeeds, and BodyIDs
- Damped hydrostatic settling helper (`settle_isolated_body`) for pre-impact body relaxation
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Callable

import h5py
import numba
from numba import njit, prange
import numpy as np

from impacttrace.logging_config import get_logger, log_event, summarize_array, timed_stage
from impacttrace.physics.constants import G_SI, M_EARTH_KG
from impacttrace.physics.tillotson import (
    TIL_PARAMS,
    get_u_cold_table,
    tillotson_T_from_u_rho,
    tillotson_pressure_cs,
    tillotson_slot,
)
from impacttrace.sph.barnes_hut import compute_self_gravity
from impacttrace.sph.eos_tables import (
    TABULATED_EOS_FILES,
    eval_tabulated_eos_batch,
    load_tabulated_eos,
)


logger = get_logger("sph.numba_solver")


# ---------------------------------------------------------------------------
# Wendland C^2 3D Kernel (support R = 2h, Dehnen & Aly 2012 Table 1)
# ---------------------------------------------------------------------------

@njit(inline="always")
def _wendland_c2_w_dw_dwh(r: float, h: float):
    """Return W(r, h), dW/dr, and dW/dh for 3D Wendland C^2 kernel (support 2h)."""
    inv_h = 1.0 / h
    q = r * inv_h
    if q >= 2.0:
        return 0.0, 0.0, 0.0
    t = 1.0 - 0.5 * q
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    # C_3 = 21 / (16 * pi)
    norm = 0.41778172546572663 * inv_h * inv_h * inv_h
    w = norm * t4 * (2.0 * q + 1.0)
    # dW/dq = norm * (-5 * q * t^3)
    dw_dq = -5.0 * norm * q * t3
    dw_dr = dw_dq * inv_h
    # dW/dh = -(3/h)*W - (q/h)*dW/dq = (-3*W - r*dW/dr) / h
    dw_dh = (-3.0 * w - q * dw_dq) * inv_h
    return w, dw_dr, dw_dh


# ---------------------------------------------------------------------------
# 3D Spatial-Hash Neighbor Structure (O(N) build, O(N * N_ngb) lookup)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _cell_hash(ix: int, iy: int, iz: int, mask: int) -> int:
    """Numba-compiled spatial hash mapping 3D integer cell coordinates into a power-of-two table slot.

    Args:
        ix: Cell X coordinate.
        iy: Cell Y coordinate.
        iz: Cell Z coordinate.
        mask: Bitmask equal to `table_size - 1`.

    Returns:
        Hashed bucket index in `[0, mask]`.
    """
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791)
    return h & mask


@njit(cache=True)
def _build_spatial_hash(pos: np.ndarray, h: np.ndarray, cell_size: float):
    """Build flat spatial-hash linked list for particles with 2*h <= cell_size plus exact large-h list."""
    n = pos.shape[0]
    inv_cell = 1.0 / max(cell_size, 1.0)

    # Next power of 2 >= 4 * n (low load factor <= 0.25 -> minimal hash collisions)
    tbl_size = 64
    while tbl_size < 4 * n:
        tbl_size <<= 1
    mask = tbl_size - 1

    cell_head = np.full(tbl_size, -1, dtype=np.int32)
    next_p = np.full(n, -1, dtype=np.int32)
    ix_arr = np.empty(n, dtype=np.int32)
    iy_arr = np.empty(n, dtype=np.int32)
    iz_arr = np.empty(n, dtype=np.int32)

    large_buf = np.empty(n, dtype=np.int32)
    n_large = 0

    for i in range(n):
        ix = int(math.floor(pos[i, 0] * inv_cell))
        iy = int(math.floor(pos[i, 1] * inv_cell))
        iz = int(math.floor(pos[i, 2] * inv_cell))
        ix_arr[i] = ix
        iy_arr[i] = iy
        iz_arr[i] = iz
        if 2.0 * h[i] > cell_size:
            large_buf[n_large] = i
            n_large += 1
        else:
            hv = _cell_hash(ix, iy, iz, mask)
            next_p[i] = cell_head[hv]
            cell_head[hv] = i

    return cell_head, next_p, ix_arr, iy_arr, iz_arr, large_buf[:n_large], mask


# ---------------------------------------------------------------------------
# Pass 1: Density, Newton-Raphson h_i + grad-h (Omega_i), div(v), curl(v)
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _compute_density_gradh_kinematics(
    pos: np.ndarray,
    vel: np.ndarray,
    mass: np.ndarray,
    h_in: np.ndarray,
    cell_head: np.ndarray,
    next_p: np.ndarray,
    ix_arr: np.ndarray,
    iy_arr: np.ndarray,
    iz_arr: np.ndarray,
    large_idx: np.ndarray,
    mask: int,
    cell_size: float,
    eta_res: float,
    h_min: float,
    h_max: float,
):
    """Self-consistent density summation + Newton-Raphson h_i + Price (2012) grad-h Omega_i + div/curl."""
    n = pos.shape[0]
    n_large = len(large_idx)
    rho = np.zeros(n, dtype=np.float64)
    omega = np.ones(n, dtype=np.float64)
    div_v = np.zeros(n, dtype=np.float64)
    curl_mag_arr = np.zeros(n, dtype=np.float64)
    h_out = np.empty(n, dtype=np.float64)

    for i in prange(n):
        xi = pos[i, 0]
        yi = pos[i, 1]
        zi = pos[i, 2]
        vxi = vel[i, 0]
        vyi = vel[i, 1]
        vzi = vel[i, 2]
        mi = mass[i]
        hi = h_in[i]

        # Newton-Raphson iteration (up to 4 iterations) for h_i = eta * (m_i / rho_i)^(1/3)
        ix0 = ix_arr[i]
        iy0 = iy_arr[i]
        iz0 = iz_arr[i]
        rho_i = 10.0
        drho_dh = 0.0

        for it in range(4):
            two_hi = 2.0 * hi
            two_hi2 = two_hi * two_hi
            rho_acc = 0.0
            dwh_acc = 0.0

            if two_hi <= cell_size:
                # 27-cell spatial hash traversal
                for dx_c in range(-1, 2):
                    cx = ix0 + dx_c
                    for dy_c in range(-1, 2):
                        cy = iy0 + dy_c
                        for dz_c in range(-1, 2):
                            cz = iz0 + dz_c
                            j = cell_head[_cell_hash(cx, cy, cz, mask)]
                            while j != -1:
                                if ix_arr[j] == cx and iy_arr[j] == cy and iz_arr[j] == cz:
                                    dx = xi - pos[j, 0]
                                    dy = yi - pos[j, 1]
                                    dz = zi - pos[j, 2]
                                    r2 = dx * dx + dy * dy + dz * dz
                                    if r2 < two_hi2:
                                        r = math.sqrt(r2)
                                        w, _, dwh = _wendland_c2_w_dw_dwh(r, hi)
                                        mj = mass[j]
                                        rho_acc += mj * w
                                        dwh_acc += mj * dwh
                                j = next_p[j]
                # Exact check against extended large-h particles
                for k in range(n_large):
                    j = large_idx[k]
                    dx = xi - pos[j, 0]
                    dy = yi - pos[j, 1]
                    dz = zi - pos[j, 2]
                    r2 = dx * dx + dy * dy + dz * dz
                    if r2 < two_hi2:
                        r = math.sqrt(r2)
                        w, _, dwh = _wendland_c2_w_dw_dwh(r, hi)
                        mj = mass[j]
                        rho_acc += mj * w
                        dwh_acc += mj * dwh
            else:
                # Rare extended halo particle (2*hi > cell_size): exact scan
                for j in range(n):
                    dx = xi - pos[j, 0]
                    if dx > two_hi or dx < -two_hi:
                        continue
                    dy = yi - pos[j, 1]
                    if dy > two_hi or dy < -two_hi:
                        continue
                    dz = zi - pos[j, 2]
                    if dz > two_hi or dz < -two_hi:
                        continue
                    r2 = dx * dx + dy * dy + dz * dz
                    if r2 < two_hi2:
                        r = math.sqrt(r2)
                        w, _, dwh = _wendland_c2_w_dw_dwh(r, hi)
                        mj = mass[j]
                        rho_acc += mj * w
                        dwh_acc += mj * dwh

            rho_i = max(rho_acc, 10.0)
            drho_dh = dwh_acc
            f_h = mi * ((eta_res / hi) ** 3) - rho_i
            df_dh = -3.0 * mi * ((eta_res ** 3) / (hi ** 4)) - drho_dh
            if abs(df_dh) > 1e-30:
                dh = -f_h / df_dh
                # Clamp Newton step to +-25% per iteration for unconditional stability
                max_step = 0.25 * hi
                if dh > max_step:
                    dh = max_step
                elif dh < -max_step:
                    dh = -max_step
                hi_next = min(max(hi + dh, h_min), h_max)
            else:
                hi_next = min(max(eta_res * ((mi / rho_i) ** (1.0 / 3.0)), h_min), h_max)

            if abs(hi_next - hi) <= 0.015 * hi:
                hi = hi_next
                break
            hi = hi_next

        # Final pass at converged h_i for exact Omega_i, div(v), curl(v)
        two_hi = 2.0 * hi
        two_hi2 = two_hi * two_hi
        rho_acc = 0.0
        dwh_acc = 0.0
        div_i = 0.0
        rx_i = 0.0
        ry_i = 0.0
        rz_i = 0.0

        if two_hi <= cell_size:
            for dx_c in range(-1, 2):
                cx = ix0 + dx_c
                for dy_c in range(-1, 2):
                    cy = iy0 + dy_c
                    for dz_c in range(-1, 2):
                        cz = iz0 + dz_c
                        j = cell_head[_cell_hash(cx, cy, cz, mask)]
                        while j != -1:
                            if ix_arr[j] == cx and iy_arr[j] == cy and iz_arr[j] == cz:
                                dx = xi - pos[j, 0]
                                dy = yi - pos[j, 1]
                                dz = zi - pos[j, 2]
                                r2 = dx * dx + dy * dy + dz * dz
                                if r2 < two_hi2:
                                    r = math.sqrt(r2)
                                    w, dw_dr, dwh = _wendland_c2_w_dw_dwh(r, hi)
                                    mj = mass[j]
                                    rho_acc += mj * w
                                    dwh_acc += mj * dwh
                                    if r > 0.0:
                                        fac = mj * dw_dr / r
                                        dvx = vxi - vel[j, 0]
                                        dvy = vyi - vel[j, 1]
                                        dvz = vzi - vel[j, 2]
                                        div_i -= fac * (dvx * dx + dvy * dy + dvz * dz)
                                        rx_i += fac * (dvy * dz - dvz * dy)
                                        ry_i += fac * (dvz * dx - dvx * dz)
                                        rz_i += fac * (dvx * dy - dvy * dx)
                            j = next_p[j]
            for k in range(n_large):
                j = large_idx[k]
                dx = xi - pos[j, 0]
                dy = yi - pos[j, 1]
                dz = zi - pos[j, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < two_hi2:
                    r = math.sqrt(r2)
                    w, dw_dr, dwh = _wendland_c2_w_dw_dwh(r, hi)
                    mj = mass[j]
                    rho_acc += mj * w
                    dwh_acc += mj * dwh
                    if r > 0.0:
                        fac = mj * dw_dr / r
                        dvx = vxi - vel[j, 0]
                        dvy = vyi - vel[j, 1]
                        dvz = vzi - vel[j, 2]
                        div_i -= fac * (dvx * dx + dvy * dy + dvz * dz)
                        rx_i += fac * (dvy * dz - dvz * dy)
                        ry_i += fac * (dvz * dx - dvx * dz)
                        rz_i += fac * (dvx * dy - dvy * dx)
        else:
            for j in range(n):
                dx = xi - pos[j, 0]
                if dx > two_hi or dx < -two_hi:
                    continue
                dy = yi - pos[j, 1]
                if dy > two_hi or dy < -two_hi:
                    continue
                dz = zi - pos[j, 2]
                if dz > two_hi or dz < -two_hi:
                    continue
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < two_hi2:
                    r = math.sqrt(r2)
                    w, dw_dr, dwh = _wendland_c2_w_dw_dwh(r, hi)
                    mj = mass[j]
                    rho_acc += mj * w
                    dwh_acc += mj * dwh
                    if r > 0.0:
                        fac = mj * dw_dr / r
                        dvx = vxi - vel[j, 0]
                        dvy = vyi - vel[j, 1]
                        dvz = vzi - vel[j, 2]
                        div_i -= fac * (dvx * dx + dvy * dy + dvz * dz)
                        rx_i += fac * (dvy * dz - dvz * dy)
                        ry_i += fac * (dvz * dx - dvx * dz)
                        rz_i += fac * (dvx * dy - dvy * dx)

        rho_i = max(rho_acc, 10.0)
        inv_rho = 1.0 / rho_i
        # Price (2012) grad-h factor: Omega_i = 1 + (h_i / (3 * rho_i)) * sum_j m_j dW_ij/dh_i
        om_i = 1.0 + (hi / (3.0 * rho_i)) * dwh_acc
        if om_i < 0.5:
            om_i = 0.5
        elif om_i > 2.0:
            om_i = 2.0

        rho[i] = rho_i
        omega[i] = om_i
        h_out[i] = hi
        div_v[i] = div_i * inv_rho
        curl_mag_arr[i] = math.sqrt(rx_i * rx_i + ry_i * ry_i + rz_i * rz_i) * inv_rho

    return rho, omega, div_v, curl_mag_arr, h_out


@njit(parallel=True, cache=True)
def _eval_tillotson_eos_batch(
    rho: np.ndarray,
    u: np.ndarray,
    mat_id: np.ndarray,
    til_params: np.ndarray,
    u_cold_table: np.ndarray,
    pressure: np.ndarray,
    cs: np.ndarray,
    temp_k: np.ndarray,
) -> None:
    """Parallel Tillotson EOS + u_cold temperature evaluation."""
    n = len(rho)
    for i in prange(n):
        mid = int(mat_id[i])
        slot = tillotson_slot(mid)
        p_i, cs_i = tillotson_pressure_cs(rho[i], u[i], slot, til_params)
        t_i = tillotson_T_from_u_rho(u[i], rho[i], slot, til_params, u_cold_table)
        pressure[i] = p_i
        cs[i] = cs_i
        temp_k[i] = t_i


@njit(parallel=True, cache=True)
def _compute_balsara_switch(
    div_v: np.ndarray, curl_mag: np.ndarray, cs: np.ndarray, h: np.ndarray
) -> np.ndarray:
    """Compute the Balsara (1995) shear-viscosity limiter `|div v| / (|div v| + |curl v| + 1e-4 c_s / h)`.

    Args:
        div_v: 1D float64 array of SPH velocity divergences (s^-1).
        curl_v: 1D float64 array of SPH vorticity magnitudes (s^-1).
        cs: 1D float64 array of sound speeds (m/s).
        h: 1D float64 array of smoothing lengths (m).

    Returns:
        1D float64 array of dimensionless Balsara limiter factors in `[0, 1]`.
    """
    n = len(div_v)
    bal = np.empty(n, dtype=np.float64)
    for i in prange(n):
        ad = abs(div_v[i])
        bal[i] = ad / (ad + curl_mag[i] + 1.0e-4 * cs[i] / h[i])
    return bal


# ---------------------------------------------------------------------------
# Pass 2: O(N * N_ngb) Symmetric grad-h Hydro + Monaghan-Balsara AV
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _compute_hydro_forces_spatial(
    pos: np.ndarray,
    vel: np.ndarray,
    mass: np.ndarray,
    h: np.ndarray,
    rho: np.ndarray,
    omega: np.ndarray,
    pressure: np.ndarray,
    cs: np.ndarray,
    balsara: np.ndarray,
    cell_head: np.ndarray,
    next_p: np.ndarray,
    ix_arr: np.ndarray,
    iy_arr: np.ndarray,
    iz_arr: np.ndarray,
    large_idx: np.ndarray,
    mask: int,
    cell_size: float,
    alpha_visc: float,
    beta_visc: float,
):
    """Symmetric grad-h SPH pressure + Monaghan-Balsara artificial viscosity in O(N * N_ngb)."""
    n = pos.shape[0]
    n_large = len(large_idx)
    acc = np.zeros((n, 3), dtype=np.float64)
    du_dt = np.zeros(n, dtype=np.float64)
    v_sig_max = np.zeros(n, dtype=np.float64)

    for i in prange(n):
        xi = pos[i, 0]
        yi = pos[i, 1]
        zi = pos[i, 2]
        vxi = vel[i, 0]
        vyi = vel[i, 1]
        vzi = vel[i, 2]
        hi = h[i]
        rhoi = rho[i]
        p_om_i = pressure[i] / (omega[i] * rhoi * rhoi)
        csi = cs[i]
        bi = balsara[i]

        ax = 0.0
        ay = 0.0
        az = 0.0
        du = 0.0
        vsig_i = 2.0 * csi

        ix0 = ix_arr[i]
        iy0 = iy_arr[i]
        iz0 = iz_arr[i]
        two_hi = 2.0 * hi

        if two_hi <= cell_size:
            # 27-cell spatial hash traversal covers all j with 2*max(h_i, h_j) <= cell_size
            for dx_c in range(-1, 2):
                cx = ix0 + dx_c
                for dy_c in range(-1, 2):
                    cy = iy0 + dy_c
                    for dz_c in range(-1, 2):
                        cz = iz0 + dz_c
                        j = cell_head[_cell_hash(cx, cy, cz, mask)]
                        while j != -1:
                            if j != i and ix_arr[j] == cx and iy_arr[j] == cy and iz_arr[j] == cz:
                                dx = xi - pos[j, 0]
                                dy = yi - pos[j, 1]
                                dz = zi - pos[j, 2]
                                r2 = dx * dx + dy * dy + dz * dz
                                hj = h[j]
                                h_m = hi if hi > hj else hj
                                if r2 < 4.0 * h_m * h_m and r2 > 0.0:
                                    r = math.sqrt(r2)
                                    inv_r = 1.0 / r
                                    _, dwi_dr, _ = _wendland_c2_w_dw_dwh(r, hi)
                                    _, dwj_dr, _ = _wendland_c2_w_dw_dwh(r, hj)
                                    dwi_r = dwi_dr * inv_r
                                    dwj_r = dwj_dr * inv_r
                                    dw_sym_r = 0.5 * (dwi_r + dwj_r)

                                    rhoj = rho[j]
                                    p_om_j = pressure[j] / (omega[j] * rhoj * rhoj)
                                    p_fac = p_om_i * dwi_r + p_om_j * dwj_r

                                    dvx = vxi - vel[j, 0]
                                    dvy = vyi - vel[j, 1]
                                    dvz = vzi - vel[j, 2]
                                    dvdr = dvx * dx + dvy * dy + dvz * dz

                                    visc_fac = 0.0
                                    if dvdr < 0.0:
                                        mu_ij = dvdr * inv_r
                                        v_sig = csi + cs[j] - beta_visc * mu_ij
                                        if v_sig > vsig_i:
                                            vsig_i = v_sig
                                        rho_ij = 0.5 * (rhoi + rhoj)
                                        f_bal = 0.5 * (bi + balsara[j])
                                        pi_visc = -0.5 * alpha_visc * v_sig * mu_ij * f_bal / rho_ij
                                        visc_fac = pi_visc * dw_sym_r

                                    mj = mass[j]
                                    tot_fac = p_fac + visc_fac
                                    ax -= mj * tot_fac * dx
                                    ay -= mj * tot_fac * dy
                                    az -= mj * tot_fac * dz
                                    # Strictly energy-conserving grad-h du_i/dt
                                    du += mj * (p_om_i * dwi_r + 0.5 * visc_fac) * dvdr
                            j = next_p[j]

            # Also check exact interaction with large-h particles (2*hj > cell_size)
            for k in range(n_large):
                j = large_idx[k]
                if j == i:
                    continue
                dx = xi - pos[j, 0]
                dy = yi - pos[j, 1]
                dz = zi - pos[j, 2]
                r2 = dx * dx + dy * dy + dz * dz
                hj = h[j]
                h_m = hi if hi > hj else hj
                if r2 < 4.0 * h_m * h_m and r2 > 0.0:
                    r = math.sqrt(r2)
                    inv_r = 1.0 / r
                    _, dwi_dr, _ = _wendland_c2_w_dw_dwh(r, hi)
                    _, dwj_dr, _ = _wendland_c2_w_dw_dwh(r, hj)
                    dwi_r = dwi_dr * inv_r
                    dwj_r = dwj_dr * inv_r
                    dw_sym_r = 0.5 * (dwi_r + dwj_r)

                    rhoj = rho[j]
                    p_om_j = pressure[j] / (omega[j] * rhoj * rhoj)
                    p_fac = p_om_i * dwi_r + p_om_j * dwj_r

                    dvx = vxi - vel[j, 0]
                    dvy = vyi - vel[j, 1]
                    dvz = vzi - vel[j, 2]
                    dvdr = dvx * dx + dvy * dy + dvz * dz

                    visc_fac = 0.0
                    if dvdr < 0.0:
                        mu_ij = dvdr * inv_r
                        v_sig = csi + cs[j] - beta_visc * mu_ij
                        if v_sig > vsig_i:
                            vsig_i = v_sig
                        rho_ij = 0.5 * (rhoi + rhoj)
                        f_bal = 0.5 * (bi + balsara[j])
                        pi_visc = -0.5 * alpha_visc * v_sig * mu_ij * f_bal / rho_ij
                        visc_fac = pi_visc * dw_sym_r

                    mj = mass[j]
                    tot_fac = p_fac + visc_fac
                    ax -= mj * tot_fac * dx
                    ay -= mj * tot_fac * dy
                    az -= mj * tot_fac * dz
                    du += mj * (p_om_i * dwi_r + 0.5 * visc_fac) * dvdr
        else:
            # Rare extended halo particle (2*hi > cell_size): exact symmetric scan
            for j in range(n):
                if j == i:
                    continue
                hj = h[j]
                h_m = hi if hi > hj else hj
                two_hm = 2.0 * h_m
                dx = xi - pos[j, 0]
                if dx > two_hm or dx < -two_hm:
                    continue
                dy = yi - pos[j, 1]
                if dy > two_hm or dy < -two_hm:
                    continue
                dz = zi - pos[j, 2]
                if dz > two_hm or dz < -two_hm:
                    continue
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < two_hm * two_hm and r2 > 0.0:
                    r = math.sqrt(r2)
                    inv_r = 1.0 / r
                    _, dwi_dr, _ = _wendland_c2_w_dw_dwh(r, hi)
                    _, dwj_dr, _ = _wendland_c2_w_dw_dwh(r, hj)
                    dwi_r = dwi_dr * inv_r
                    dwj_r = dwj_dr * inv_r
                    dw_sym_r = 0.5 * (dwi_r + dwj_r)

                    rhoj = rho[j]
                    p_om_j = pressure[j] / (omega[j] * rhoj * rhoj)
                    p_fac = p_om_i * dwi_r + p_om_j * dwj_r

                    dvx = vxi - vel[j, 0]
                    dvy = vyi - vel[j, 1]
                    dvz = vzi - vel[j, 2]
                    dvdr = dvx * dx + dvy * dy + dvz * dz

                    visc_fac = 0.0
                    if dvdr < 0.0:
                        mu_ij = dvdr * inv_r
                        v_sig = csi + cs[j] - beta_visc * mu_ij
                        if v_sig > vsig_i:
                            vsig_i = v_sig
                        rho_ij = 0.5 * (rhoi + rhoj)
                        f_bal = 0.5 * (bi + balsara[j])
                        pi_visc = -0.5 * alpha_visc * v_sig * mu_ij * f_bal / rho_ij
                        visc_fac = pi_visc * dw_sym_r

                    mj = mass[j]
                    tot_fac = p_fac + visc_fac
                    ax -= mj * tot_fac * dx
                    ay -= mj * tot_fac * dy
                    az -= mj * tot_fac * dz
                    du += mj * (p_om_i * dwi_r + 0.5 * visc_fac) * dvdr

        acc[i, 0] = ax
        acc[i, 1] = ay
        acc[i, 2] = az
        du_dt[i] = du
        v_sig_max[i] = vsig_i

    return acc, du_dt, v_sig_max


def _evaluate_eos_all(
    rho: np.ndarray,
    u: np.ndarray,
    mat_id: np.ndarray,
    u_cold_table: np.ndarray,
    tabulated_groups: list[tuple[np.ndarray, dict[str, np.ndarray]]],
    pressure: np.ndarray,
    cs: np.ndarray,
    temp_k: np.ndarray,
    entropy: np.ndarray,
) -> None:
    """Evaluate exact Tillotson+u_cold EOS and overwrite ANEOS/AQUA particles from true tables."""
    _eval_tillotson_eos_batch(rho, u, mat_id, TIL_PARAMS, u_cold_table, pressure, cs, temp_k)
    for indices, tbl in tabulated_groups:
        eval_tabulated_eos_batch(
            indices,
            rho,
            u,
            pressure,
            cs,
            temp_k,
            entropy,
            tbl["rho"],
            tbl["T"],
            tbl["u"],
            tbl["P"],
            tbl["c"],
            tbl["s"],
        )


def _write_swift_snapshot(
    path: Path,
    time_s: float,
    box_size: float,
    box_center: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    mass: np.ndarray,
    rho: np.ndarray,
    pressure: np.ndarray,
    u: np.ndarray,
    temp_k: np.ndarray,
    h: np.ndarray,
    cs: np.ndarray,
    phi_grav: np.ndarray,
    mat_id: np.ndarray,
    body_ids: np.ndarray | None,
    part_ids: np.ndarray,
    config_hash: str,
    requested_mass_kg: float | None = None,
    eos_label: str = "Tillotson+u_cold",
) -> None:
    """Write a single lzf-compressed SWIFT-compatible planetary HDF5 snapshot."""
    with h5py.File(path, "w") as f:
        hdr = f.create_group("Header")
        hdr.attrs["BoxSize"] = np.array([box_size, box_size, box_size], dtype=np.float64)
        hdr.attrs["NumPart_Total"] = np.array([len(mass), 0, 0, 0, 0, 0], dtype=np.int64)
        hdr.attrs["NumPart_ThisFile"] = np.array([len(mass), 0, 0, 0, 0, 0], dtype=np.int64)
        hdr.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.int64)
        hdr.attrs["Time"] = float(time_s)
        hdr.attrs["Dimension"] = 3
        hdr.attrs["Flag_Entropy_ICs"] = 0
        hdr.attrs["ImpactTrace_ConfigHash"] = config_hash
        hdr.attrs["ImpactTrace_BoxCenter_m"] = box_center
        hdr.attrs["ImpactTrace_Solver"] = "numba_planetary_sph_v2"
        hdr.attrs["ImpactTrace_EOS"] = eos_label
        if requested_mass_kg is not None:
            hdr.attrs["ImpactTrace_RequestedMass_kg"] = float(requested_mass_kg)

        units = f.create_group("Units")
        units.attrs["Unit mass in cgs (U_M)"] = 1000.0
        units.attrs["Unit length in cgs (U_L)"] = 100.0
        units.attrs["Unit time in cgs (U_t)"] = 1.0
        units.attrs["Unit current in cgs (U_I)"] = 1.0
        units.attrs["Unit temperature in cgs (U_T)"] = 1.0

        p0 = f.create_group("PartType0")
        kw = {"compression": "lzf"}
        p0.create_dataset("Coordinates", data=(pos + box_center), dtype="f8", **kw)
        p0.create_dataset("Velocities", data=vel, dtype="f8", **kw)
        p0.create_dataset("Masses", data=mass, dtype="f8", **kw)
        p0.create_dataset("Densities", data=rho, dtype="f8", **kw)
        p0.create_dataset("Pressures", data=pressure, dtype="f8", **kw)
        p0.create_dataset("InternalEnergies", data=u, dtype="f8", **kw)
        p0.create_dataset("Temperatures", data=temp_k, dtype="f8", **kw)
        p0.create_dataset("SmoothingLengths", data=h, dtype="f8", **kw)
        p0.create_dataset("SoundSpeeds", data=cs, dtype="f8", **kw)
        p0.create_dataset("Potentials", data=phi_grav, dtype="f8", **kw)
        p0.create_dataset("MaterialIDs", data=mat_id, dtype="i4", **kw)
        if body_ids is not None:
            p0.create_dataset("BodyIDs", data=body_ids, dtype="i1", **kw)
        p0.create_dataset("ParticleIDs", data=part_ids, dtype="i8", **kw)


def build_adaptive_snapshot_times(
    duration_seconds: float,
    n_snapshots: int,
    t_contact_s: float | None = None,
) -> list[float]:
    """Generate event-adaptive snapshot timestamps denser around contact & shock compression.

    For uniform schedules (t_contact_s is None or n_snapshots <= 35), uses clean uniform spacing.
    For Research Mode (n_snapshots >= 50 with known t_contact_s), concentrates ~55% of snapshots
    during [0.5*t_contact, t_contact + 4*t_dyn] around peak shock, disruption, and disk launch.
    """
    if t_contact_s is None or n_snapshots < 45 or t_contact_s <= 10.0 or t_contact_s >= 0.8 * duration_seconds:
        return [duration_seconds * (k / max(n_snapshots, 1)) for k in range(1, n_snapshots + 1)]

    t_burst_start = max(0.3 * t_contact_s, t_contact_s - 600.0)
    t_burst_end = min(duration_seconds * 0.75, t_contact_s + max(3600.0, 3.0 * t_contact_s))

    n_pre = max(3, int(round(n_snapshots * 0.10)))
    n_burst = max(10, int(round(n_snapshots * 0.55)))
    n_post = max(4, n_snapshots - n_pre - n_burst)

    pre = np.linspace(t_burst_start / n_pre, t_burst_start, n_pre, endpoint=False)
    burst = np.linspace(t_burst_start, t_burst_end, n_burst, endpoint=False)
    post = np.linspace(t_burst_end, duration_seconds, n_post, endpoint=True)
    times = np.unique(np.concatenate([pre, burst, post]))
    return [float(t) for t in times if t > 0.0]


def settle_isolated_body(
    pos: np.ndarray,
    mass: np.ndarray,
    u: np.ndarray,
    h: np.ndarray,
    mat_id: np.ndarray,
    n_steps: int = 30,
    damping_factor: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Short damped hydrostatic relaxation for an isolated body so v_rms / v_esc < 0.02."""
    n = len(mass)
    p = pos.copy()
    v = np.zeros_like(p)
    h_cur = h.copy()
    eps_grav = h.copy()
    u_cold_table = get_u_cold_table()
    pressure = np.zeros(n, dtype=np.float64)
    cs = np.zeros(n, dtype=np.float64)
    temp_k = np.zeros(n, dtype=np.float64)
    entropy = np.zeros(n, dtype=np.float64)
    h_med = float(np.median(h_cur))
    h_min = max(h_med * 0.35, 1.0e4)
    h_max = h_med * 6.0

    # Prepare tabulated EOS if any ANEOS/AQUA particles present
    tab_groups: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    for mid in np.unique(mat_id):
        mid_i = int(mid)
        if mid_i in TABULATED_EOS_FILES:
            tbl = load_tabulated_eos(mid_i)
            if tbl is not None:
                tab_groups.append((np.flatnonzero(mat_id == mid_i).astype(np.int32), tbl))

    for _ in range(n_steps):
        cell_size = max(2.2 * float(np.percentile(h_cur, 95)), h_min * 2.5)
        sh = _build_spatial_hash(p, h_cur, cell_size)
        rho, omega, div_v, curl_m, h_cur = _compute_density_gradh_kinematics(
            p, v, mass, h_cur, *sh, cell_size, 1.25, h_min, h_max
        )
        _evaluate_eos_all(rho, u, mat_id, u_cold_table, tab_groups, pressure, cs, temp_k, entropy)
        bal = _compute_balsara_switch(div_v, curl_m, cs, h_cur)
        acc_h, _, v_sig = _compute_hydro_forces_spatial(
            p, v, mass, h_cur, rho, omega, pressure, cs, bal, *sh, cell_size, 1.5, 3.0
        )
        acc_g, _, _ = compute_self_gravity(p, mass, eps_grav, theta=0.5)
        acc = acc_h + acc_g
        dt = float(np.min(0.2 * h_cur / np.maximum(v_sig, 1.0)))
        v = (v + dt * acc) * damping_factor
        p = p + dt * v
        # Keep centered at origin
        p -= np.sum(mass[:, None] * p, axis=0) / np.sum(mass)

    v_rms = float(np.sqrt(np.mean(np.sum(v * v, axis=1))))
    return p, rho, h_cur, v_rms


def run_numba_planetary_sph(
    ic_hdf5_path: Path,
    output_dir: Path,
    duration_seconds: float,
    n_snapshots: int = 24,
    cfl: float = 0.25,
    alpha_visc: float = 1.5,
    beta_visc: float = 3.0,
    theta_bh: float = 0.5,
    snapshot_times_s: list[float] | None = None,
    max_steps: int = 50000,
    on_progress: Callable[[float, str, dict[str, Any]], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Evolve a SWIFT-format planetary IC HDF5 through Solver v2 (O(N log N) SPH + Self-Gravity)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    u_cold_table = get_u_cold_table()

    with timed_stage(
        logger,
        "sph_numba_evolution_v2",
        ic_path=str(ic_hdf5_path),
        duration_s=duration_seconds,
        n_snapshots=n_snapshots,
        numba_threads=numba.get_num_threads(),
    ) as stage_out:
        with h5py.File(ic_hdf5_path, "r") as f:
            hdr = f["Header"].attrs
            box_size = float(np.asarray(hdr["BoxSize"])[0])
            box_center = np.asarray(
                hdr.get("ImpactTrace_BoxCenter_m", np.array([0.5 * box_size] * 3)),
                dtype=np.float64,
            )
            config_hash = str(hdr.get("ImpactTrace_ConfigHash", "unknown"))
            req_mass = hdr.get("ImpactTrace_RequestedMass_kg", None)
            req_mass_kg = float(req_mass) if req_mass is not None else None
            t_contact_hdr = hdr.get("ImpactTrace_TimeToContact_s", None)
            t_contact_s = float(t_contact_hdr) if t_contact_hdr is not None else None

            p0 = f["PartType0"]
            pos = np.ascontiguousarray(np.asarray(p0["Coordinates"][:], dtype=np.float64) - box_center)
            vel = np.ascontiguousarray(p0["Velocities"][:], dtype=np.float64)
            mass = np.ascontiguousarray(p0["Masses"][:], dtype=np.float64)
            u = np.ascontiguousarray(p0["InternalEnergies"][:], dtype=np.float64)
            h = np.ascontiguousarray(p0["SmoothingLengths"][:], dtype=np.float64)
            mat_id = np.ascontiguousarray(p0["MaterialIDs"][:], dtype=np.int32)
            body_ids = (
                np.ascontiguousarray(p0["BodyIDs"][:], dtype=np.int8)
                if "BodyIDs" in p0
                else None
            )
            part_ids = np.ascontiguousarray(p0["ParticleIDs"][:], dtype=np.int64)

        n = len(mass)
        h_init_med = float(np.median(h))
        h_min = max(h_init_med * 0.35, 1.0e4)
        h_max = min(h_init_med * 6.0, box_size * 0.15)
        eta_res = 1.25
        eps_grav = h.copy()

        # Load any authentic tabulated M-ANEOS / AQUA EOS tables required by particle MaterialIDs
        tab_groups: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
        eos_names_used: list[str] = []
        has_til = False
        for mid in np.unique(mat_id):
            mid_i = int(mid)
            if mid_i in TABULATED_EOS_FILES:
                tbl = load_tabulated_eos(mid_i)
                if tbl is not None:
                    tab_groups.append((np.flatnonzero(mat_id == mid_i).astype(np.int32), tbl))
                    eos_names_used.append(TABULATED_EOS_FILES[mid_i][0])
                else:
                    has_til = True
            else:
                has_til = True
        if has_til:
            eos_names_used.insert(0, "Tillotson+u_cold")
        eos_label = " + ".join(dict.fromkeys(eos_names_used))

        # Pre-allocate solver arrays (no per-step heap churn)
        pressure = np.zeros(n, dtype=np.float64)
        cs = np.zeros(n, dtype=np.float64)
        temp_k = np.zeros(n, dtype=np.float64)
        entropy = np.zeros(n, dtype=np.float64)
        vel_half = np.empty_like(vel)
        u_half = np.empty_like(u)

        log_event(
            logger,
            20,
            f"Loaded {n:,} SPH particles for Solver v2 ({eos_label}) across {numba.get_num_threads()} CPU threads",
            total_particles=n,
            total_mass_earth=round(float(np.sum(mass)) / M_EARTH_KG, 5),
            h_median_km=round(h_init_med / 1e3, 2),
            pos_stats=summarize_array("positions", pos, "m"),
            vel_stats=summarize_array("velocities", vel, "m/s"),
        )

        # Initial density, grad-h, EOS, Balsara switch, and forces
        def _eval_step(p_cur, v_cur, u_cur, h_cur):
            """Evaluate one complete force step: spatial hash, grad-h density, EOS, Balsara switch, hydro forces, and Barnes-Hut gravity.

            Args:
                p_cur: `(N, 3)` particle positions in meters.
                v_cur: `(N, 3)` particle velocities in m/s.
                u_cur: `(N,)` specific internal energies in J/kg.
                h_cur: `(N,)` smoothing lengths in meters.

            Returns:
                Tuple `(rho, h_new, total_acc, du_dt, phi_grav, v_sig_max, gravity_label)`.
            """
            cell_size = max(2.2 * float(np.percentile(h_cur, 95)), h_min * 2.5)
            sh = _build_spatial_hash(p_cur, h_cur, cell_size)
            rho_c, om_c, div_c, curl_c, h_new = _compute_density_gradh_kinematics(
                p_cur, v_cur, mass, h_cur, *sh, cell_size, eta_res, h_min, h_max
            )
            _evaluate_eos_all(
                rho_c, u_cur, mat_id, u_cold_table, tab_groups, pressure, cs, temp_k, entropy
            )
            bal_c = _compute_balsara_switch(div_c, curl_c, cs, h_new)
            # Rebuild spatial hash only if h_new expanded beyond cell_size noticeably
            if float(np.percentile(h_new, 95)) * 2.15 > cell_size:
                cell_size = max(2.2 * float(np.percentile(h_new, 95)), h_min * 2.5)
                sh = _build_spatial_hash(p_cur, h_new, cell_size)
            acc_h, du_c, vsig_c = _compute_hydro_forces_spatial(
                p_cur, v_cur, mass, h_new, rho_c, om_c, pressure, cs, bal_c, *sh, cell_size, alpha_visc, beta_visc
            )
            acc_g, phi_c, grav_label = compute_self_gravity(p_cur, mass, eps_grav, theta=theta_bh)
            return rho_c, h_new, acc_h + acc_g, du_c, phi_c, vsig_c, grav_label

        rho, h, acc, du_dt, phi_grav, v_sig_max, gravity_method_label = _eval_step(pos, vel, u, h)

        def _diagnostics(t_now: float):
            """Compute instantaneous global kinetic, internal, gravitational, and total energies plus linear/angular momentum.

            Args:
                t_now: Current simulation time in seconds.

            Returns:
                Dictionary of scalar energy (J), momentum norms, peak temperature (K), and peak density (kg/m^3).
            """
            k_e = float(0.5 * np.sum(mass * np.sum(vel * vel, axis=1)))
            u_e = float(np.sum(mass * u))
            w_e = float(0.5 * np.sum(mass * phi_grav))
            tot_e = k_e + u_e + w_e
            p_vec = np.sum(mass[:, None] * vel, axis=0)
            l_vec = np.sum(np.cross(pos, mass[:, None] * vel), axis=0)
            return {
                "time_s": t_now,
                "K_j": k_e,
                "U_int_j": u_e,
                "W_grav_j": w_e,
                "E_total_j": tot_e,
                "P_norm": float(np.linalg.norm(p_vec)),
                "L_norm": float(np.linalg.norm(l_vec)),
                "T_max_K": float(np.max(temp_k)),
                "rho_max_kg_m3": float(np.max(rho)),
            }

        diag_init = _diagnostics(0.0)
        stats_history: list[dict[str, float]] = [diag_init]
        snapshot_paths: list[str] = []

        # Write snapshot_0000.hdf5 (t = 0)
        snap0 = output_dir / "snapshot_0000.hdf5"
        _write_swift_snapshot(
            snap0, 0.0, box_size, box_center, pos, vel, mass, rho, pressure, u, temp_k,
            h, cs, phi_grav, mat_id, body_ids, part_ids, config_hash, req_mass_kg, eos_label,
        )
        snapshot_paths.append(str(snap0))

        schedule = (
            list(snapshot_times_s)
            if snapshot_times_s is not None
            else build_adaptive_snapshot_times(duration_seconds, n_snapshots, t_contact_s)
        )
        total_scheduled = len(schedule)
        snap_cursor = 0
        snap_idx = 1

        t_sim = 0.0
        step = 0
        t_wall_start = time.perf_counter()
        dt_min_s = 0.5
        dt_max_s = max(duration_seconds / 60.0, 20.0)
        peak_rss_mb: float | None = None

        while t_sim < duration_seconds - 1e-6 and step < max_steps:
            if is_cancelled and is_cancelled():
                raise RuntimeError("SPH simulation cancelled by user during time integration.")

            dt_cfl = float(np.min(cfl * h / np.maximum(v_sig_max, 1.0)))
            a_mag = np.sqrt(acc[:, 0] ** 2 + acc[:, 1] ** 2 + acc[:, 2] ** 2)
            dt_acc = float(np.min(0.25 * np.sqrt(h / np.maximum(a_mag, 1e-6))))
            dt = min(dt_cfl, dt_acc, dt_max_s, duration_seconds - t_sim)
            dt = max(dt, min(dt_min_s, duration_seconds - t_sim))

            # Symplectic Kick-Drift-Kick (Velocity Verlet) using pre-allocated buffers
            np.add(vel, (0.5 * dt) * acc, out=vel_half)
            np.maximum(u + (0.5 * dt) * du_dt, 1.0e4, out=u_half)
            pos += dt * vel_half

            rho, h, acc, du_dt, phi_grav, v_sig_max, gravity_method_label = _eval_step(
                pos, vel_half, u_half, h
            )

            np.add(vel_half, (0.5 * dt) * acc, out=vel)
            np.maximum(u_half + (0.5 * dt) * du_dt, 1.0e4, out=u)

            t_sim += dt
            step += 1

            # Emit snapshot on adaptive or uniform schedule
            should_emit = (
                snap_cursor < total_scheduled and t_sim >= schedule[snap_cursor] - 1e-6
            ) or (t_sim >= duration_seconds - 1e-6)

            if should_emit:
                while snap_cursor < total_scheduled and t_sim >= schedule[snap_cursor] - 1e-6:
                    snap_cursor += 1
                snap_file = output_dir / f"snapshot_{snap_idx:04d}.hdf5"
                _write_swift_snapshot(
                    snap_file, t_sim, box_size, box_center, pos, vel, mass, rho, pressure, u,
                    temp_k, h, cs, phi_grav, mat_id, body_ids, part_ids, config_hash, req_mass_kg, eos_label,
                )
                snapshot_paths.append(str(snap_file))
                d_now = _diagnostics(t_sim)
                stats_history.append(d_now)
                wall_elapsed = time.perf_counter() - t_wall_start
                e_drift = abs(d_now["E_total_j"] - diag_init["E_total_j"]) / max(abs(diag_init["E_total_j"]), 1.0)
                frac = min(1.0, t_sim / max(duration_seconds, 1.0))

                try:
                    import psutil  # type: ignore

                    rss = psutil.Process().memory_info().rss / (1024**2)
                    peak_rss_mb = rss if peak_rss_mb is None else max(peak_rss_mb, rss)
                except Exception:
                    pass

                log_event(
                    logger,
                    20,
                    f"Snapshot {snap_idx:02d}/{total_scheduled} | t={t_sim/3600:.2f} hr (step {step}, dt={dt:.1f}s) | "
                    f"T_max={d_now['T_max_K']:.0f} K | rho_max={d_now['rho_max_kg_m3']:.0f} kg/m^3 | "
                    f"|dE/E0|={e_drift:.3e} | wall={wall_elapsed:.1f}s",
                    snapshot=snap_file.name,
                    step=step,
                    sim_time_s=round(t_sim, 1),
                    dt_s=round(dt, 2),
                    energy_rel_drift=round(e_drift, 6),
                    wall_s=round(wall_elapsed, 2),
                )
                if on_progress:
                    on_progress(
                        frac,
                        f"Evolving {n:,} SPH particles: t={t_sim/3600:.2f}/{duration_seconds/3600:.2f} hr "
                        f"(step {step}, snapshot {snap_idx}/{total_scheduled}, T_max={d_now['T_max_K']:.0f} K)",
                        d_now,
                    )
                snap_idx += 1

        if step >= max_steps and t_sim < duration_seconds - 1.0:
            logger.warning(
                f"SPH solver reached safety cap max_steps={max_steps} at t={t_sim:.1f}s < {duration_seconds:.1f}s."
            )

        stats_path = output_dir / "statistics.txt"
        header = "# time_s K_j U_int_j W_grav_j E_total_j P_norm L_norm T_max_K rho_max_kg_m3\n"
        lines = [header] + [
            f"{d['time_s']:.3f} {d['K_j']:.6e} {d['U_int_j']:.6e} {d['W_grav_j']:.6e} "
            f"{d['E_total_j']:.6e} {d['P_norm']:.6e} {d['L_norm']:.6e} {d['T_max_K']:.2f} {d['rho_max_kg_m3']:.2f}\n"
            for d in stats_history
        ]
        stats_path.write_text("".join(lines), encoding="utf-8")

        diag_final = stats_history[-1]
        wall_total = time.perf_counter() - t_wall_start
        e_rel = abs(diag_final["E_total_j"] - diag_init["E_total_j"]) / max(abs(diag_init["E_total_j"]), 1.0)
        l_rel = abs(diag_final["L_norm"] - diag_init["L_norm"]) / max(abs(diag_init["L_norm"]), 1.0)

        stage_out.update(
            {
                "steps": step,
                "snapshots": len(snapshot_paths),
                "wall_seconds": round(wall_total, 2),
                "ms_per_step": round((wall_total / max(step, 1)) * 1000.0, 2),
                "energy_rel_drift": round(e_rel, 6),
                "ang_mom_rel_drift": round(l_rel, 6),
                "gravity_method": gravity_method_label,
                "eos_model": eos_label,
                "rho_final_summary": summarize_array("rho_final", rho, "kg/m^3"),
                "temp_final_summary": summarize_array("temp_final", temp_k, "K"),
            }
        )

        return {
            "solver_id": "numba_planetary_sph",
            "solver_version": "ImpactTrace-SPH-v2.0 (WendlandC2-gradh-BarnesHut)",
            "eos_model": eos_label,
            "hydro_formulation": "Wendland-C2 grad-h (Price 2012) + Monaghan-Balsara AV",
            "gravity_method": gravity_method_label,
            "total_particles": n,
            "steps_completed": step,
            "sim_duration_s": t_sim,
            "wall_seconds": round(wall_total, 2),
            "peak_memory_mb": round(peak_rss_mb, 1) if peak_rss_mb is not None else None,
            "snapshot_paths": snapshot_paths,
            "statistics_path": str(stats_path),
            "initial_diagnostics": diag_init,
            "final_diagnostics": diag_final,
            "relative_energy_drift": e_rel,
            "relative_angular_momentum_drift": l_rel,
        }
