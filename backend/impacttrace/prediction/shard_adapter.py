"""Stateless adapter to C:\\RESEARCH\\shard\\SPH.table (6D water-aware SPH outcome catalogue).

Reads the real 960-row SHARD SPH.table without modifying the upstream repository and
performs 6D multilinear (log-mass) interpolation over valid non-crashed hypercube corners.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from impacttrace.config import settings
from impacttrace.physics.constants import M_EARTH_KG, M_SUN_KG
from impacttrace.schemas.common import MethodLabel
from impacttrace.schemas.prediction import CompatibilityReport, RawModelPrediction


M_EARTH_PER_MSUN = M_SUN_KG / M_EARTH_KG


class ShardCatalogueInterpolator:
    """Stateless 6D SPH outcome catalogue reader and interpolator."""

    def __init__(self) -> None:
        """Init.
        """
        self._loaded = False
        self._axes: list[np.ndarray] = []
        self._rows: dict[tuple[int, int, int, int, int, int], dict[str, float]] = {}

    def _ensure_loaded(self) -> None:
        """Ensure loaded.
        """
        if self._loaded:
            return
        table_path = settings.shard_table_path
        if not table_path.exists():
            raise FileNotFoundError(f"SHARD SPH.table not found at {table_path}")

        raw = np.loadtxt(table_path, skiprows=1)
        # Columns: 0=id, 1=code, 2=v, 3=alpha, 4=mtot(Msun), 5=gamma, 6=wft(%), 7=wfp(%),
        # 8=Nbig, 9=mfr(mtot), 10..17=LR(r,phi_r,th_r,v,phi_v,th_v,m,wf),
        # 18..25=SLR(r,phi_r,th_r,v,phi_v,th_v,m,wf)
        v_ax = np.unique(raw[:, 2])
        a_ax = np.unique(raw[:, 3])
        m_ax = np.unique(raw[:, 4])
        g_ax = np.unique(raw[:, 5])
        wt_ax = np.unique(raw[:, 6])
        wp_ax = np.unique(raw[:, 7])
        self._axes = [v_ax, a_ax, m_ax, g_ax, wt_ax, wp_ax]

        for row in raw:
            if row[8] < 0:  # crashed / sentinel row
                continue
            key = (
                int(np.argmin(np.abs(v_ax - row[2]))),
                int(np.argmin(np.abs(a_ax - row[3]))),
                int(np.argmin(np.abs(m_ax - row[4]))),
                int(np.argmin(np.abs(g_ax - row[5]))),
                int(np.argmin(np.abs(wt_ax - row[6]))),
                int(np.argmin(np.abs(wp_ax - row[7]))),
            )
            self._rows[key] = {
                "Nbig": float(row[8]),
                "mfr": max(0.0, float(row[9])),
                "lr_m_frac": max(0.0, float(row[16])),
                # SPH.table cols 17 & 25 store W_i = M_{w,i} / M_{w,tot} in [0, 1] (retained water share),
                # NOT bulk remnant water percentage (B-07 fix).
                "lr_w_share": max(0.0, min(1.0, float(row[17]))),
                "slr_m_frac": max(0.0, float(row[24])) if row[24] > 0 else 0.0,
                "slr_w_share": max(0.0, min(1.0, float(row[25]))) if row[25] >= 0 else 0.0,
            }
        self._loaded = True

    def predict(
        self,
        mapped_features: dict[str, float],
        compatibility: CompatibilityReport,
    ) -> RawModelPrediction:
        """Interpolate remnant masses and bulk water fractions across the 6D SHARD `SPH.table` hypercube.

        Args:
            features: Mapped 6D feature dictionary (`M_tot`, `gamma`, `b`, `v_mutual`, `wft_pct`, `wfp_pct`).

        Returns:
            `RawModelPrediction` with bulk water fractions converted from retained water shares.
        """
        self._ensure_loaded()
        m_tot_earth = float(mapped_features["M_tot"])
        m_tot_msun = m_tot_earth / M_EARTH_PER_MSUN
        query = [
            float(mapped_features["v_mutual"]),
            float(mapped_features["impact_angle_deg"]),
            m_tot_msun,
            float(mapped_features["gamma"]),
            float(mapped_features["wft_pct"]),
            float(mapped_features["wfp_pct"]),
        ]

        brackets: list[list[tuple[int, float]]] = []
        for dim, (val, ax) in enumerate(zip(query, self._axes)):
            clamped = float(np.clip(val, ax[0], ax[-1]))
            hi = int(np.searchsorted(ax, clamped, side="right"))
            hi = min(max(hi, 1), len(ax) - 1)
            lo = hi - 1
            if dim == 2:  # log-mass interpolation matching SHARD
                t = (math.log(clamped) - math.log(ax[lo])) / max(math.log(ax[hi]) - math.log(ax[lo]), 1e-12)
            else:
                t = (clamped - ax[lo]) / max(ax[hi] - ax[lo], 1e-12)
            t = max(0.0, min(1.0, t))
            brackets.append([(lo, 1.0 - t), (hi, t)])

        acc = {k: 0.0 for k in ("Nbig", "mfr", "lr_m_frac", "lr_w_share", "slr_m_frac", "slr_w_share")}
        w_sum = 0.0
        corners_used = 0

        for combo in itertools.product(*brackets):
            key = tuple(idx for idx, _ in combo)
            weight = 1.0
            for _, w in combo:
                weight *= w
            if weight <= 0.0:
                continue
            entry = self._rows.get(key)
            if entry is None:
                continue
            for k in acc:
                acc[k] += weight * entry[k]
            w_sum += weight
            corners_used += 1

        if w_sum <= 0.0:
            raise RuntimeError("No valid non-crashed SHARD catalogue corners found for query.")

        for k in acc:
            acc[k] /= w_sum

        m_lr = acc["lr_m_frac"] * m_tot_earth
        m_slr = acc["slr_m_frac"] * m_tot_earth if acc["Nbig"] >= 1.5 and acc["slr_m_frac"] > 0.02 else 0.0
        debris_mass = max(0.0, m_tot_earth - m_lr - m_slr)

        if m_slr > 0.0:
            regime = "Hit-and-Run"
        elif m_lr >= 0.92 * m_tot_earth:
            regime = "Perfect Merger"
        elif m_lr >= 0.50 * m_tot_earth:
            regime = "Partial Accretion"
        elif m_lr >= 0.10 * m_tot_earth:
            regime = "Erosion"
        else:
            regime = "Catastrophic Disruption"

        m_tar = m_tot_earth / (1.0 + float(mapped_features["gamma"]))
        m_imp = m_tot_earth - m_tar
        # Total system water mass [M_earth] -> convert retained share W_i to bulk remnant water fraction
        m_w_tot = m_tar * (float(mapped_features["wft_pct"]) / 100.0) + m_imp * (
            float(mapped_features["wfp_pct"]) / 100.0
        )
        lr_wf = min(1.0, max(0.0, (acc["lr_w_share"] * m_w_tot) / max(m_lr, 1e-12))) if m_lr > 0 else None
        slr_wf = (
            min(1.0, max(0.0, (acc["slr_w_share"] * m_w_tot) / max(m_slr, 1e-12)))
            if m_slr > 0
            else None
        )

        return RawModelPrediction(
            model_id="shard_catalogue_v1",
            model_version="1.1.0-sph-table",
            method=MethodLabel.CATALOGUE,
            collision_regime=regime,
            largest_remnant_mass_earth=round(m_lr, 6),
            largest_remnant_mass_ratio=round(m_lr / m_tar, 6) if m_tar > 0 else None,
            largest_remnant_iron_fraction=None,
            largest_remnant_water_fraction=round(lr_wf, 5) if lr_wf is not None else None,
            second_remnant_mass_earth=round(m_slr, 6),
            second_remnant_mass_ratio=round(m_slr / m_imp, 6) if m_imp > 0 and m_slr > 0 else 0.0,
            second_remnant_iron_fraction=None,
            second_remnant_water_fraction=round(slr_wf, 5) if slr_wf is not None else None,
            debris_mass_earth=round(debris_mass, 6),
            uncertainty_note=(
                f"Interpolated across {corners_used} valid 6D SPH.table hypercube corners "
                "(SHARD catalogue, 20,000 SPH particles per body; cols 17/25 converted from retained water share "
                "W_i = M_w,i / M_w,tot to bulk remnant water fraction). Iron fraction is not tracked by SHARD."
            ),
            compatibility=compatibility,
            raw_extra={
                "corners_used": corners_used,
                "interpolated_Nbig": round(acc["Nbig"], 3),
                "interpolated_fragment_mass_frac": round(acc["mfr"], 4),
                "lr_retained_water_share": round(acc["lr_w_share"], 5),
                "slr_retained_water_share": round(acc["slr_w_share"], 5),
                "total_initial_water_earth": round(m_w_tot, 6),
            },
        )


shard_interpolator = ShardCatalogueInterpolator()
