"""Unit-aware external HDF5 snapshot loader (SWIFT / Gadget-2 / PlanIt formats).

Provides:
1. Unit-aware SWIFT / Gadget-2 HDF5 snapshot loader (`load_external_sph_snapshot_si`)
   that automatically reads HDF5 `Units` (converting CGS or arbitrary internal units to
   canonical ImpactTrace SI) so external snapshots can be post-processed and benchmarked
   directly without unit bugs.
2. Optional validation helper (`get_planit_reference_snapshots`) when external reference
   snapshots are present in the parent workspace.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from impacttrace.config import settings
from impacttrace.physics.constants import M_EARTH_KG


def load_external_sph_snapshot_si(snapshot_path: Path) -> dict[str, Any]:
    """Read a SWIFT / planit-1 HDF5 snapshot and convert all particle arrays to exact SI units."""
    with h5py.File(snapshot_path, "r") as f:
        hdr = f["Header"].attrs
        # Read SWIFT Units group (U_M [g], U_L [cm], U_t [s]) -> convert to SI (kg, m, s)
        u_m_si = 1.0
        u_l_si = 1.0
        u_t_si = 1.0
        if "Units" in f:
            u_attrs = f["Units"].attrs
            u_m_cgs = float(np.asarray(u_attrs.get("Unit mass in cgs (U_M)", 1000.0)).flat[0])
            u_l_cgs = float(np.asarray(u_attrs.get("Unit length in cgs (U_L)", 100.0)).flat[0])
            u_t_cgs = float(np.asarray(u_attrs.get("Unit time in cgs (U_t)", 1.0)).flat[0])
            u_m_si = u_m_cgs / 1000.0
            u_l_si = u_l_cgs / 100.0
            u_t_si = u_t_cgs

        u_v_si = u_l_si / u_t_si
        u_rho_si = u_m_si / (u_l_si**3)
        u_p_si = u_m_si / (u_l_si * u_t_si**2)
        u_u_si = u_v_si**2

        p0 = f["PartType0"]
        pos = np.asarray(p0["Coordinates"][:], dtype=np.float64) * u_l_si
        vel = np.asarray(p0["Velocities"][:], dtype=np.float64) * u_v_si
        masses = np.asarray(p0["Masses"][:], dtype=np.float64) * u_m_si
        rho = np.asarray(p0["Densities"][:], dtype=np.float64) * u_rho_si if "Densities" in p0 else None
        press = np.asarray(p0["Pressures"][:], dtype=np.float64) * u_p_si if "Pressures" in p0 else None
        u_int = (
            np.asarray(p0["InternalEnergies"][:], dtype=np.float64) * u_u_si
            if "InternalEnergies" in p0
            else None
        )
        h_arr = (
            np.asarray(p0["SmoothingLengths"][:], dtype=np.float64) * u_l_si
            if "SmoothingLengths" in p0
            else None
        )
        pot = (
            np.asarray(p0["Potentials"][:], dtype=np.float64) * u_u_si
            if "Potentials" in p0
            else None
        )
        mat_ids = np.asarray(p0["MaterialIDs"][:], dtype=np.int32) if "MaterialIDs" in p0 else None
        rem_ids = np.asarray(p0["RemnantIDs"][:], dtype=np.int32) if "RemnantIDs" in p0 else None

        box_size = np.asarray(hdr.get("BoxSize", [0.0, 0.0, 0.0]), dtype=np.float64) * u_l_si
        if box_size.size >= 3 and np.all(box_size > 0):
            pos = pos - 0.5 * box_size[:3]
        time_s = float(np.asarray(hdr.get("Time", 0.0)).flat[0]) * u_t_si

    return {
        "snapshot_path": str(snapshot_path),
        "time_s": time_s,
        "box_size_m": box_size,
        "pos_m": pos,
        "vel_m_s": vel,
        "masses_kg": masses,
        "total_mass_earth": float(np.sum(masses)) / M_EARTH_KG,
        "densities_kg_m3": rho,
        "pressures_pa": press,
        "internal_energies_j_kg": u_int,
        "smoothing_lengths_m": h_arr,
        "potentials_j_kg": pot,
        "material_ids": mat_ids,
        "reference_remnant_ids": rem_ids,
        "unit_conversions_to_si": {"U_M_kg": u_m_si, "U_L_m": u_l_si, "U_t_s": u_t_si},
    }


def get_planit_reference_snapshots() -> dict[str, Path]:
    """Return optional validation benchmark HDF5 snapshots if an external `planit-1` folder is present."""
    base = settings.workspace_root / "planit-1" / "tests" / "testdata"
    out: dict[str, Path] = {}
    if base.exists():
        for p in sorted(base.glob("*.hdf5")):
            out[p.stem] = p
    return out
