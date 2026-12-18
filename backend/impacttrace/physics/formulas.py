"""Component 1: Analytic planetary and two-body collision physics formulas (SI)."""

from __future__ import annotations

import math
import numpy as np

from impacttrace.physics.constants import G_SI, M_EARTH_KG, R_EARTH_M
from impacttrace.schemas.common import ErrorCode, ImpactTraceError


def _require_positive(value: float, name: str) -> float:
    """Ensure a physical scalar quantity is strictly positive and finite.

    Args:
        val: Numeric value to validate.
        name: Parameter name included in the error message.

    Raises:
        ValueError: If `val` is non-positive, NaN, or infinite.
    """
    if not math.isfinite(value) or value <= 0.0:
        raise ImpactTraceError(
            ErrorCode.INVALID_INPUT,
            f"Parameter '{name}' must be finite and strictly positive (got {value}).",
            field_paths=[name],
        )
    return float(value)


def sphere_volume(radius_m: float) -> float:
    """V = 4/3 * pi * R^3 [m^3]."""
    r = _require_positive(radius_m, "radius_m")
    return (4.0 / 3.0) * math.pi * (r**3)


def mean_density(mass_kg: float, radius_m: float) -> float:
    """rho_bar = M / V [kg/m^3]."""
    m = _require_positive(mass_kg, "mass_kg")
    return m / sphere_volume(radius_m)


def surface_gravity(mass_kg: float, radius_m: float) -> float:
    """g = G * M / R^2 [m/s^2]."""
    m = _require_positive(mass_kg, "mass_kg")
    r = _require_positive(radius_m, "radius_m")
    return G_SI * m / (r**2)


def escape_velocity(mass_kg: float, radius_m: float) -> float:
    """v_esc = sqrt(2 * G * M / R) [m/s]."""
    m = _require_positive(mass_kg, "mass_kg")
    r = _require_positive(radius_m, "radius_m")
    return math.sqrt(2.0 * G_SI * m / r)


def mutual_escape_velocity(
    m1_kg: float, m2_kg: float, separation_m: float
) -> float:
    """v_esc,mut = sqrt(2 * G * (M1 + M2) / r) [m/s].

    Convention: for contact mutual escape velocity, pass separation_m = R1 + R2.
    """
    m1 = _require_positive(m1_kg, "m1_kg")
    m2 = _require_positive(m2_kg, "m2_kg")
    r = _require_positive(separation_m, "separation_m")
    return math.sqrt(2.0 * G_SI * (m1 + m2) / r)


def reduced_mass(m1_kg: float, m2_kg: float) -> float:
    """mu = M1 * M2 / (M1 + M2) [kg]."""
    m1 = _require_positive(m1_kg, "m1_kg")
    m2 = _require_positive(m2_kg, "m2_kg")
    return (m1 * m2) / (m1 + m2)


def impact_kinetic_energy(m1_kg: float, m2_kg: float, v_rel_m_s: float) -> float:
    """E_k = 0.5 * mu * v_rel^2 in the two-body center-of-mass frame [J]."""
    if not math.isfinite(v_rel_m_s) or v_rel_m_s < 0.0:
        raise ImpactTraceError(
            ErrorCode.INVALID_INPUT,
            f"Relative speed must be finite and non-negative (got {v_rel_m_s}).",
            field_paths=["v_rel_m_s"],
        )
    mu = reduced_mass(m1_kg, m2_kg)
    return 0.5 * mu * (v_rel_m_s**2)


def specific_impact_energy(m1_kg: float, m2_kg: float, v_rel_m_s: float) -> float:
    """Q_R = 0.5 * mu * v_rel^2 / (M1 + M2) [J/kg] (Leinhardt & Stewart 2012)."""
    ek = impact_kinetic_energy(m1_kg, m2_kg, v_rel_m_s)
    return ek / (m1_kg + m2_kg)


def gravitational_potential_energy(
    m1_kg: float, m2_kg: float, separation_m: float
) -> float:
    """U = -G * M1 * M2 / r [J] (point-mass / spherical exterior approximation)."""
    m1 = _require_positive(m1_kg, "m1_kg")
    m2 = _require_positive(m2_kg, "m2_kg")
    r = _require_positive(separation_m, "separation_m")
    return -G_SI * m1 * m2 / r


def critical_spin_rate(mass_kg: float, radius_m: float) -> float:
    """Breakup angular velocity omega_crit = sqrt(G * M / R^3) [rad/s]."""
    m = _require_positive(mass_kg, "mass_kg")
    r = _require_positive(radius_m, "radius_m")
    return math.sqrt(G_SI * m / (r**3))


def moment_of_inertia_spherical(
    mass_kg: float, radius_m: float, inertia_factor: float = 0.4
) -> float:
    """I = k * M * R^2 [kg m^2]. Note: k = 0.4 is uniform-sphere reference only."""
    m = _require_positive(mass_kg, "mass_kg")
    r = _require_positive(radius_m, "radius_m")
    if not (0.0 < inertia_factor <= 0.67):
        raise ImpactTraceError(
            ErrorCode.INVALID_INPUT,
            f"Moment of inertia factor must be in (0, 0.67] (got {inertia_factor}).",
            field_paths=["inertia_factor"],
        )
    return inertia_factor * m * (r**2)


def rigid_spin_angular_momentum(
    inertia_kg_m2: float, omega_rad_s: list[float] | np.ndarray
) -> np.ndarray:
    """L_spin = I * omega [kg m^2 / s] for spherical rigid rotation."""
    _require_positive(inertia_kg_m2, "inertia_kg_m2")
    w = np.asarray(omega_rad_s, dtype=float)
    if w.shape != (3,) or not np.all(np.isfinite(w)):
        raise ImpactTraceError(
            ErrorCode.INVALID_INPUT,
            "Angular velocity vector must be a finite 3-vector.",
            field_paths=["omega_rad_s"],
        )
    return inertia_kg_m2 * w


def linear_momentum(masses_kg: np.ndarray, velocities_m_s: np.ndarray) -> np.ndarray:
    """P = sum(m_i * v_i) [kg m / s]."""
    m = np.asarray(masses_kg, dtype=float)
    v = np.asarray(velocities_m_s, dtype=float)
    return np.sum(m[:, None] * v, axis=0)


def orbital_angular_momentum(
    masses_kg: np.ndarray, positions_m: np.ndarray, velocities_m_s: np.ndarray
) -> np.ndarray:
    """L = sum(r_i x (m_i * v_i)) [kg m^2 / s]."""
    m = np.asarray(masses_kg, dtype=float)
    r = np.asarray(positions_m, dtype=float)
    v = np.asarray(velocities_m_s, dtype=float)
    return np.sum(np.cross(r, m[:, None] * v), axis=0)


def estimate_rocky_radius_m(
    mass_earth: float,
    iron_fraction: float = 0.30,
    water_fraction: float = 0.0,
) -> float:
    """Self-compression-aware rocky/iron/water mass-radius relation (Zeng et al. 2016/2019).

    Used ONLY as a clearly labelled analytic estimate for quick previews or when
    an ML remnant mass/iron fraction lacks a hydrostatic WoMa profile.
    """
    m = _require_positive(mass_earth, "mass_earth")
    z_fe = max(0.0, min(1.0, float(iron_fraction)))
    z_w = max(0.0, min(1.0 - z_fe, float(water_fraction)))
    z_sil = max(0.0, 1.0 - z_fe - z_w)

    # Zeng et al. (2016) power-law scaling for pure iron, pure MgSiO3, and pure H2O
    # R(M) / R_earth ~ c * M^0.27 (valid roughly 0.01 - 15 M_earth)
    exponent = 0.272 if m >= 0.1 else 0.30
    r_iron = 0.79 * (m**exponent)
    r_sil = 1.06 * (m**exponent)
    r_water = 1.32 * (m**0.275)

    # Volume-additive mixing approximation
    vol_mix = z_fe * (r_iron**3) + z_sil * (r_sil**3) + z_w * (r_water**3)
    return (vol_mix ** (1.0 / 3.0)) * R_EARTH_M
