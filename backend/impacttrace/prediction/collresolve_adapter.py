"""Pure-Python analytic implementation of Leinhardt & Stewart (2012) / collresolve LS2012.

Ported from C:\\RESEARCH\\collresolve\\collresolve.c (Apache 2.0) to provide a fast,
zero-compiler-dependency analytic baseline across wide mass/velocity regimes.
"""

from __future__ import annotations

import math

from impacttrace.physics.constants import G_SI, M_EARTH_KG
from impacttrace.schemas.collision import CollisionConfiguration
from impacttrace.schemas.common import MethodLabel
from impacttrace.schemas.prediction import CompatibilityReport, RawModelPrediction


def predict_ls2012(
    config: CollisionConfiguration,
    compatibility: CompatibilityReport,
) -> RawModelPrediction:
    """Leinhardt & Stewart (2012) analytic collision scaling laws."""
    kin = config.kinematics
    if kin.impactor_mass_earth > kin.target_mass_earth:
        m_tar = kin.impactor_mass_earth
        m_imp = kin.target_mass_earth
        r_tar = kin.impactor_radius_m
        r_imp = kin.target_radius_m
    else:
        m_tar = kin.target_mass_earth
        m_imp = kin.impactor_mass_earth
        r_tar = kin.target_radius_m
        r_imp = kin.impactor_radius_m
    m_tot = m_tar + m_imp
    gamma = m_imp / m_tar
    b = kin.impact_parameter_b
    v_rel = kin.contact_speed_m_s

    # Interacting projectile mass fraction alpha_interact (LS2012 Eq. 11)
    l_overlap = (r_tar + r_imp) * (1.0 - b)
    if l_overlap >= 2.0 * r_imp:
        alpha_int = 1.0
    elif l_overlap <= 0.0:
        alpha_int = 0.0
    else:
        alpha_int = (3.0 * r_imp * (l_overlap**2) - (l_overlap**3)) / (4.0 * (r_imp**3))
    alpha_int = max(0.0, min(1.0, alpha_int))

    # Critical grazing impact parameter b_crit = R_tar / (R_tar + R_imp)
    b_crit = r_tar / (r_tar + r_imp)
    is_grazing = b > b_crit

    # Specific impact energy Q_R and disruption threshold Q*_RD (LS2012 gravity regime)
    # Constants from collresolve.c: c_star = 1.9, mu_bar = 0.36
    c_star = 1.9
    mu_bar = 0.36
    rho_1 = 1000.0  # reference density 1 g/cm^3 in SI
    m_tot_kg = m_tot * M_EARTH_KG
    r_c1 = ((3.0 * m_tot_kg) / (4.0 * math.pi * rho_1)) ** (1.0 / 3.0)
    q_rd_star_g1 = c_star * (4.0 / 5.0) * math.pi * rho_1 * G_SI * (r_c1**2)

    # Equal-mass to unequal-mass correction
    gamma_factor = ((gamma + 1.0) ** 2) / (4.0 * gamma)
    q_rd_star_0 = q_rd_star_g1 * (gamma_factor ** (2.0 / (3.0 * mu_bar) - 1.0))

    # Oblique impact correction
    mu_alpha = (alpha_int * m_imp * m_tar) / (alpha_int * m_imp + m_tar) if alpha_int > 0 else 0.0
    mu_full = (m_imp * m_tar) / m_tot
    q_rd_star_prime = (
        q_rd_star_0 * ((mu_full / max(mu_alpha, 1e-12)) ** (2.0 - 1.5 * mu_bar))
        if alpha_int > 1e-6
        else q_rd_star_0 * 1e6
    )

    q_r = kin.specific_impact_energy_j_kg
    ratio = q_r / max(q_rd_star_prime, 1e-12)

    # Determine regime and remnant masses
    if kin.normalized_impact_velocity <= 1.05 and not is_grazing:
        regime = "Perfect Merger"
        m_lr = m_tot
        m_slr = 0.0
    elif is_grazing and kin.normalized_impact_velocity >= 1.1 and ratio < 1.8:
        regime = "Hit-and-Run"
        # Target retains most of its mass; projectile survives partially eroded
        m_lr = m_tar * (1.0 - 0.1 * min(ratio, 1.0))
        m_slr = m_imp * max(0.1, 1.0 - 0.35 * min(ratio, 1.8))
    elif is_grazing and kin.normalized_impact_velocity < 1.1:
        regime = "Graze-and-Merge"
        m_lr = 0.95 * m_tot
        m_slr = 0.0
    elif ratio >= 1.8:
        regime = "Supercatastrophic Disruption"
        m_lr = m_tot * 0.1 * ((ratio / 1.8) ** (-1.5))
        m_slr = 0.0
    else:
        # Linear erosion / partial accretion law: M_lr / M_tot = 1 - 0.5 * Q_R / Q*_RD'
        m_lr = m_tot * max(0.0, 1.0 - 0.5 * ratio)
        m_slr = 0.0
        if m_lr >= 0.97 * m_tot:
            regime = "Perfect Merger"
        elif m_lr > m_tar:
            regime = "Partial Accretion"
        elif m_lr >= 0.5 * m_tot:
            regime = "Erosion"
        else:
            regime = "Catastrophic Disruption"

    m_lr = max(0.0, min(m_tot, m_lr))
    m_slr = max(0.0, min(m_tot - m_lr, m_slr))
    debris = max(0.0, m_tot - m_lr - m_slr)

    return RawModelPrediction(
        model_id="collresolve_ls2012_v1",
        model_version="1.0.0-analytic",
        method=MethodLabel.ANALYTIC,
        collision_regime=regime,
        largest_remnant_mass_earth=round(m_lr, 6),
        largest_remnant_mass_ratio=round(m_lr / m_tar, 6),
        largest_remnant_iron_fraction=None,
        second_remnant_mass_earth=round(m_slr, 6),
        second_remnant_mass_ratio=round(m_slr / m_imp, 6) if m_slr > 0 else 0.0,
        second_remnant_iron_fraction=None,
        debris_mass_earth=round(debris, 6),
        uncertainty_note=(
            "Analytic gravity-regime scaling law (Leinhardt & Stewart 2012, c*=1.9, mu_bar=0.36). "
            "Does not model core-mantle differentiation, iron enrichment, water loss, or spin."
        ),
        compatibility=compatibility,
        raw_extra={
            "Q_R_j_kg": q_r,
            "Q_RD_star_prime_j_kg": q_rd_star_prime,
            "Q_ratio": round(ratio, 4),
            "b_crit": round(b_crit, 4),
            "alpha_interact": round(alpha_int, 4),
        },
    )
