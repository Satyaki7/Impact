"""Component 3: Collision Configuration Engine.

Constructs a canonical, frame-tagged two-body collision configuration from two
BodyProfiles and user collision controls. Preserves exact user-selected Target
and Impactor roles (never silently swapping bodies in physical SPH geometry) and
uses exact analytical two-body Keplerian backtracking (Kegerreis et al. 2020,
Appendix A) so the impactor arrives at contact r = R_t + R_i with the exact
requested contact speed v_c and impact parameter b = sin(alpha).
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from impacttrace.physics.constants import G_SI, M_EARTH_KG
from impacttrace.physics.formulas import (
    gravitational_potential_energy,
    impact_kinetic_energy,
    linear_momentum,
    mutual_escape_velocity,
    orbital_angular_momentum,
    reduced_mass,
    specific_impact_energy,
)
from impacttrace.physics.units import convert_speed
from impacttrace.schemas.collision import (
    CollisionConfiguration,
    CollisionInputRequest,
    DerivedCollisionKinematics,
)
from impacttrace.schemas.common import ErrorCode, ImpactTraceError
from impacttrace.schemas.planet import BodyProfile


def compute_keplerian_impact_pos_vel(
    b: float,
    v_c: float,
    r: float,
    r_t: float,
    r_i: float,
    m_t: float,
    m_i: float,
) -> tuple[np.ndarray, np.ndarray, float, float, str | None]:
    """Exact analytical two-body Keplerian backtracking (Kegerreis et al. 2020, ApJ 897:161 App. A).

    Returns (rel_pos_m, rel_vel_m_s, time_to_contact_s, effective_r_m, warning_or_none)
    rotated so that at contact (distance r_c = r_t + r_i), the impactor is at
    (sqrt(1-b^2)*r_c, b*r_c, 0) with velocity purely in the -x direction (-v_c, 0, 0).
    """
    mu = G_SI * (m_t + m_i)
    r_c = r_t + r_i
    v_esc = math.sqrt(2.0 * mu / r_c)
    b = float(max(0.0, min(0.999999, b)))
    y_c = b * r_c
    warning: str | None = None

    if r <= r_c * 1.0001:
        x_c = math.sqrt(max(0.0, r_c * r_c - y_c * y_c))
        return (
            np.array([x_c, y_c, 0.0], dtype=np.float64),
            np.array([-v_c, 0.0, 0.0], dtype=np.float64),
            0.0,
            r_c,
            None,
        )

    is_parabolic = abs(v_c - v_esc) <= 1e-6 * v_esc

    if is_parabolic:
        v_c_eff = v_esc
        v = math.sqrt(2.0 * mu / r)
        y = min(v_c_eff * y_c / v, r * 0.999999)
        x = math.sqrt(max(0.0, r * r - y * y))
        arg_c = max(-1.0, min(1.0, (y_c * y_c * v_c_eff * v_c_eff) / (mu * r_c) - 1.0))
        arg_r = max(-1.0, min(1.0, (y_c * y_c * v_c_eff * v_c_eff) / (mu * r) - 1.0))
        theta_c = math.pi - math.acos(arg_c)
        theta = math.pi - math.acos(arg_r)
        alpha_ = 0.5 * theta_c
        a = float("inf")
        e = 1.0
    else:
        a = 1.0 / (2.0 / r_c - (v_c * v_c) / mu)
        disc = max(0.0, a * a - a * (v_c * v_c) * (y_c * y_c) / mu)
        r_p = min(abs(a + math.sqrt(disc)), abs(a - math.sqrt(disc)))
        e = 1.0 - r_p / a

        if v_c < v_esc and a > 0.0:
            r_a = 2.0 * a - r_p
            if r >= r_a * 0.985:
                r_old = r
                r = max(r_c * 1.05, r_a * 0.98)
                warning = (
                    f"Requested initial separation {r_old / r_c:.2f}(R_t+R_i) exceeded bound-orbit "
                    f"apoapsis ({r_a / r_c:.2f}(R_t+R_i)) for sub-escape speed; clamped to {r / r_c:.2f}(R_t+R_i)."
                )

        v_sq = max(1e-6, mu * (2.0 / r - 1.0 / a))
        v = math.sqrt(v_sq)
        y = min(v_c * y_c / v, r * 0.999999)
        x = math.sqrt(max(0.0, r * r - y * y))

        if b < 1e-9 or e < 1e-9:
            theta_c = 0.0
            theta = 0.0
            alpha_ = 0.0
        else:
            p_orb = a * (1.0 - e * e)
            theta_c = math.acos(max(-1.0, min(1.0, (1.0 - p_orb / r_c) / e)))
            theta = math.acos(max(-1.0, min(1.0, (1.0 - p_orb / r) / e)))
            sin_a = math.sqrt(max(0.0, min(1.0, (a * p_orb) / max(2.0 * a * r_c - r_c * r_c, 1e-30))))
            alpha_ = math.asin(sin_a)

    if b < 1e-9:
        phi = 0.0
    else:
        phi = alpha_ - theta_c + theta - math.asin(max(-1.0, min(1.0, y / r)))

    cos_p = math.cos(phi)
    sin_p = math.sin(phi)
    x_ = x * cos_p - y * sin_p
    y_ = x * sin_p + y * cos_p
    v_x_ = -abs(v * cos_p)
    v_y_ = abs(v * sin_p) if phi >= 0.0 else -abs(v * sin_p)
    # Wait: verify velocity rotation from (-v, 0) rotated by phi:
    # (-v)*cos(phi) - 0*sin(phi) = -v*cos(phi)
    # (-v)*sin(phi) + 0*cos(phi) = -v*sin(phi)
    # Wait: in Kegerreis/WoMa, before rotation the velocity is (-v, 0) at (x, y) ONLY if phi is
    # the counterclockwise rotation of the vector, EXCEPT WoMa defines phi with opposite sign for
    # v_y = +abs(v * sin(phi)) because gravitational deflection pulls the impactor DOWN (-y)
    # on approach from (+x, +y), so initial velocity must point slightly UP (+y) or wait:
    # Let's check: at contact (x_c > 0, y_c > 0) velocity is (-v_c, 0). Going BACKWARD in time
    # from contact, gravity pulls toward origin (-x, -y), so reversing time accelerates toward (+x, +y),
    # meaning earlier in time v_y was MORE NEGATIVE? No: forward in time dv_y/dt = -G M y / r^3 < 0.
    # Since v_y(contact) = 0 and dv_y/dt < 0 throughout approach, v_y(initial) MUST BE POSITIVE (> 0)!
    # That's why WoMa sets v_y_ = +abs(v * sin(phi))!
    v_y_ = abs(v * sin_p)

    # Analytical time until contact (Kegerreis et al. 2020, Appendix A)
    if b < 1e-9:
        if is_parabolic:
            t_r = math.sqrt(2.0 * r**3 / (9.0 * mu))
            t_c = math.sqrt(2.0 * r_c**3 / (9.0 * mu))
        elif a > 0.0:
            w = max(1e-30, 1.0 / r - (v * v) / (2.0 * mu))
            w_c = max(1e-30, 1.0 / r_c - (v_c * v_c) / (2.0 * mu))
            wr = max(0.0, min(1.0, w * r))
            wr_c = max(0.0, min(1.0, w_c * r_c))
            t_r = (math.asin(math.sqrt(wr)) - math.sqrt(wr * (1.0 - wr))) / math.sqrt(2.0 * mu * w**3)
            t_c = (math.asin(math.sqrt(wr_c)) - math.sqrt(wr_c * (1.0 - wr_c))) / math.sqrt(2.0 * mu * w_c**3)
        else:
            w = max(1e-30, abs(1.0 / r - (v * v) / (2.0 * mu)))
            wr = w * r
            wr_c = w * r_c
            t_r = (math.sqrt(wr * wr + wr) - math.log(math.sqrt(wr) + math.sqrt(1.0 + wr))) / math.sqrt(2.0 * mu * w**3)
            t_c = (math.sqrt(wr_c * wr_c + wr_c) - math.log(math.sqrt(wr_c) + math.sqrt(1.0 + wr_c))) / math.sqrt(2.0 * mu * w**3)
    else:
        if is_parabolic:
            E = math.tan(0.5 * (math.pi - theta))
            E_c = math.tan(0.5 * (math.pi - theta_c))
            M = E + (E**3) / 3.0
            M_c = E_c + (E_c**3) / 3.0
            r_p_par = mu * (1.0 + math.cos(math.pi - theta)) / max(v * v, 1e-30)
            t_r = math.sqrt(2.0 * max(r_p_par, 1.0) ** 3 / mu) * M
            t_c = math.sqrt(2.0 * max(r_p_par, 1.0) ** 3 / mu) * M_c
        elif a > 0.0:
            cos_nu = math.cos(math.pi - theta)
            cos_nu_c = math.cos(math.pi - theta_c)
            E = math.acos(max(-1.0, min(1.0, (e + cos_nu) / max(1.0 + e * cos_nu, 1e-12))))
            E_c = math.acos(max(-1.0, min(1.0, (e + cos_nu_c) / max(1.0 + e * cos_nu_c, 1e-12))))
            M = E - e * math.sin(E)
            M_c = E_c - e * math.sin(E_c)
            t_r = math.sqrt(a**3 / mu) * M
            t_c = math.sqrt(a**3 / mu) * M_c
        else:
            cos_nu = math.cos(math.pi - theta)
            cos_nu_c = math.cos(math.pi - theta_c)
            cosh_H = max(1.0, (e + cos_nu) / max(1.0 + e * cos_nu, 1e-12))
            cosh_Hc = max(1.0, (e + cos_nu_c) / max(1.0 + e * cos_nu_c, 1e-12))
            H = math.acosh(cosh_H)
            H_c = math.acosh(cosh_Hc)
            M = -H + e * math.sinh(H)
            M_c = -H_c + e * math.sinh(H_c)
            t_r = math.sqrt(-(a**3) / mu) * M
            t_c = math.sqrt(-(a**3) / mu) * M_c

    t_contact = max(0.0, float(t_r - t_c))
    return (
        np.array([x_, y_, 0.0], dtype=np.float64),
        np.array([v_x_, v_y_, 0.0], dtype=np.float64),
        t_contact,
        r,
        warning,
    )


def _rotate_vector_pair_to_direction(
    pos: np.ndarray, vel: np.ndarray, target_dir: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate (pos, vel) from default contact velocity (-1, 0, 0) to target_dir."""
    default_dir = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    d = target_dir / max(float(np.linalg.norm(target_dir)), 1e-12)
    dot = float(np.clip(np.dot(default_dir, d), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return pos, vel
    if dot < -1.0 + 1e-10:
        # 180 deg rotation around z-axis
        rot = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
        return rot @ pos, rot @ vel
    axis = np.cross(default_dir, d)
    s = float(np.linalg.norm(axis))
    axis /= s
    angle = math.acos(dot)
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    rot = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
    return rot @ pos, rot @ vel


def build_collision_configuration(
    req: CollisionInputRequest,
    target: BodyProfile,
    impactor: BodyProfile,
) -> CollisionConfiguration:
    """Validate and canonicalize a two-body collision configuration.

    Preserves the user's exact Target (body 0) and Impactor (body 1) roles in
    physical 3D SPH geometry even when M_imp > M_tar. ML models that require
    canonical gamma <= 1 perform role reordering explicitly inside the
    prediction compatibility layer.
    """
    warnings: list[str] = []

    m_tar_earth = float(target.total_mass.value)
    m_imp_earth = float(impactor.total_mass.value)
    m_tar_kg = m_tar_earth * M_EARTH_KG
    m_imp_kg = m_imp_earth * M_EARTH_KG
    m_tot_earth = m_tar_earth + m_imp_earth
    gamma = m_imp_earth / m_tar_earth
    canonical_gamma_le_1 = min(m_tar_earth, m_imp_earth) / max(m_tar_earth, m_imp_earth)
    mu_kg = reduced_mass(m_tar_kg, m_imp_kg)

    if m_imp_earth > m_tar_earth:
        warnings.append(
            f"Impactor ({impactor.name}, {m_imp_earth:.3f} M_earth) is more massive than Target "
            f"({target.name}, {m_tar_earth:.3f} M_earth); preserving user Target/Impactor roles in "
            f"3D SPH geometry (gamma = M_imp/M_tar = {gamma:.3f}; canonical ML ratio = {canonical_gamma_le_1:.3f})."
        )

    r_tar_m = float(target.radius.value)
    r_imp_m = float(impactor.radius.value)
    r_sum_m = r_tar_m + r_imp_m
    sep_m = req.initial_separation_radii * r_sum_m

    # Contact mutual escape velocity: v_esc,mut = sqrt(2 G (M1 + M2) / (R1 + R2))
    v_esc_mut = mutual_escape_velocity(m_tar_kg, m_imp_kg, r_sum_m)

    # Resolve impact geometry: b <-> alpha
    if req.impact_parameter is not None and req.impact_angle_deg is not None:
        expected_b = math.sin(math.radians(req.impact_angle_deg))
        if abs(expected_b - req.impact_parameter) > 0.02:
            raise ImpactTraceError(
                ErrorCode.INVALID_INPUT,
                f"Inconsistent impact_parameter ({req.impact_parameter:.4f}) and "
                f"impact_angle_deg ({req.impact_angle_deg:.2f} deg -> sin={expected_b:.4f}). "
                "Provide only one or mutually consistent values.",
                field_paths=["impact_parameter", "impact_angle_deg"],
            )
        b = float(req.impact_parameter)
        alpha_deg = float(req.impact_angle_deg)
    elif req.impact_parameter is not None:
        b = float(req.impact_parameter)
        alpha_deg = math.degrees(math.asin(max(0.0, min(1.0, b))))
    elif req.impact_angle_deg is not None:
        alpha_deg = float(req.impact_angle_deg)
        b = math.sin(math.radians(alpha_deg))
    else:
        alpha_deg = 45.0
        b = math.sin(math.radians(alpha_deg))
        warnings.append(
            "Neither impact_parameter nor impact_angle_deg provided; defaulted to 45 deg (b=0.7071)."
        )

    # Resolve impact speed according to convention
    if req.speed_unit == "v_esc_mut":
        if req.speed_convention == "v_infinity":
            v_inf = req.speed_value * v_esc_mut
            v_contact = math.sqrt(v_inf**2 + v_esc_mut**2)
        else:
            v_contact = req.speed_value * v_esc_mut
            v_inf = math.sqrt(max(0.0, v_contact**2 - v_esc_mut**2))
    else:
        v_raw_m_s = convert_speed(req.speed_value, req.speed_unit, "m/s")
        if req.speed_convention == "v_infinity":
            v_inf = v_raw_m_s
            v_contact = math.sqrt(v_inf**2 + v_esc_mut**2)
        else:
            v_contact = v_raw_m_s
            v_inf = math.sqrt(max(0.0, v_contact**2 - v_esc_mut**2))

    v_norm = v_contact / v_esc_mut
    if v_norm < 0.999:
        warnings.append(
            f"Normalized contact speed v/v_esc = {v_norm:.3f} < 1.0 (sub-escape impact; "
            "most hyperbolic giant-impact ML datasets assume v/v_esc >= 1.0)."
        )

    # Validate approach direction
    d_vec = np.asarray(req.direction_unit_vector, dtype=np.float64)
    d_norm = float(np.linalg.norm(d_vec))
    if d_norm <= 1e-12:
        raise ImpactTraceError(
            ErrorCode.INVALID_INPUT,
            "direction_unit_vector must be non-zero.",
            field_paths=["direction_unit_vector"],
        )

    # Exact two-body Keplerian backtracking so gravitational focusing yields exact (b, v_c) at contact
    rel_pos, rel_vel, t_contact_s, eff_sep_m, kep_warn = compute_keplerian_impact_pos_vel(
        b=b,
        v_c=v_contact,
        r=sep_m,
        r_t=r_tar_m,
        r_i=r_imp_m,
        m_t=m_tar_kg,
        m_i=m_imp_kg,
    )
    if kep_warn:
        warnings.append(kep_warn)
    sep_m = eff_sep_m

    rel_pos, rel_vel = _rotate_vector_pair_to_direction(rel_pos, rel_vel, d_vec)

    m_tot_kg = m_tar_kg + m_imp_kg
    if req.frame == "center_of_mass":
        target_pos = -(m_imp_kg / m_tot_kg) * rel_pos
        impactor_pos = (m_tar_kg / m_tot_kg) * rel_pos
        target_vel = -(m_imp_kg / m_tot_kg) * rel_vel
        impactor_vel = (m_tar_kg / m_tot_kg) * rel_vel
    else:
        target_pos = np.zeros(3, dtype=np.float64)
        impactor_pos = rel_pos
        target_vel = np.zeros(3, dtype=np.float64)
        impactor_vel = rel_vel

    masses = np.array([m_tar_kg, m_imp_kg])
    positions = np.vstack([target_pos, impactor_pos])
    velocities = np.vstack([target_vel, impactor_vel])

    p_tot = linear_momentum(masses, velocities)
    l_orb = orbital_angular_momentum(masses, positions, velocities)
    ek_j = impact_kinetic_energy(m_tar_kg, m_imp_kg, v_contact)
    qr_j_kg = specific_impact_energy(m_tar_kg, m_imp_kg, v_contact)
    u_init_j = gravitational_potential_energy(m_tar_kg, m_imp_kg, sep_m)

    kinematics = DerivedCollisionKinematics(
        target_mass_earth=m_tar_earth,
        impactor_mass_earth=m_imp_earth,
        total_mass_earth=m_tot_earth,
        mass_ratio_gamma=gamma,
        reduced_mass_kg=mu_kg,
        target_radius_m=r_tar_m,
        impactor_radius_m=r_imp_m,
        sum_radii_m=r_sum_m,
        initial_separation_m=sep_m,
        mutual_escape_velocity_m_s=v_esc_mut,
        contact_speed_m_s=v_contact,
        v_infinity_m_s=v_inf,
        normalized_impact_velocity=v_norm,
        impact_parameter_b=b,
        impact_angle_deg=alpha_deg,
        specific_impact_energy_j_kg=qr_j_kg,
        impact_kinetic_energy_j=ek_j,
        initial_gravitational_potential_j=u_init_j,
        target_pos_m=target_pos.tolist(),
        target_vel_m_s=target_vel.tolist(),
        impactor_pos_m=impactor_pos.tolist(),
        impactor_vel_m_s=impactor_vel.tolist(),
        total_linear_momentum_kg_m_s=p_tot.tolist(),
        orbital_angular_momentum_kg_m2_s=l_orb.tolist(),
        time_to_contact_s=round(t_contact_s, 3),
        keplerian_approach=True,
        canonical_gamma_le_1=canonical_gamma_le_1,
        swapped_roles_for_target_ordering=False,
    )

    # Deterministic SHA-256 hash of canonical physical inputs
    canonical_dict = {
        "M_tar": round(m_tar_earth, 8),
        "M_imp": round(m_imp_earth, 8),
        "Z_Fe_tar": round(target.iron_core_fraction, 6),
        "Z_Fe_imp": round(impactor.iron_core_fraction, 6),
        "Z_H2O_tar": round(target.water_mass_fraction, 6),
        "Z_H2O_imp": round(impactor.water_mass_fraction, 6),
        "spin_tar": round(target.spin_fraction_critical, 6),
        "spin_imp": round(impactor.spin_fraction_critical, 6),
        "b": round(b, 6),
        "v_norm": round(v_norm, 6),
        "sep_radii": round(sep_m / r_sum_m, 4),
        "frame": req.frame,
        "keplerian": True,
    }
    config_hash = hashlib.sha256(
        json.dumps(canonical_dict, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return CollisionConfiguration(
        config_hash=config_hash,
        target=target,
        impactor=impactor,
        kinematics=kinematics,
        geometry_convention=req.geometry_convention,
        speed_convention=req.speed_convention,
        frame=req.frame,
        method_request=req.method_request,
        warnings=warnings,
    )
