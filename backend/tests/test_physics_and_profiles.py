"""Tests for Components 1 (Physics), 2 (Profiles/WoMa/SEAGen), and 3 (Collision Config)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from impacttrace.collision.engine import build_collision_configuration
from impacttrace.physics.constants import G_SI, M_EARTH_KG, R_EARTH_M
from impacttrace.physics.formulas import (
    escape_velocity,
    impact_kinetic_energy,
    mean_density,
    mutual_escape_velocity,
    sphere_volume,
    surface_gravity,
)
from impacttrace.physics.units import convert_length, convert_mass, convert_speed
from impacttrace.profiles.service import ProfileService
from impacttrace.profiles.woma_adapter import place_particles_seagen
from impacttrace.schemas.collision import CollisionInputRequest
from impacttrace.schemas.common import ErrorCode, ImpactTraceError
from impacttrace.schemas.planet import ProfileCreateRequest


def test_earth_analytic_physics():
    vol = sphere_volume(R_EARTH_M)
    assert math.isclose(vol, 1.08321e21, rel_tol=1e-3)
    rho = mean_density(M_EARTH_KG, R_EARTH_M)
    assert 5500.0 < rho < 5530.0
    g = surface_gravity(M_EARTH_KG, R_EARTH_M)
    assert math.isclose(g, 9.82, rel_tol=1e-2)
    v_esc = escape_velocity(M_EARTH_KG, R_EARTH_M)
    assert math.isclose(v_esc, 11186.0, rel_tol=1e-2)

    v_mut = mutual_escape_velocity(M_EARTH_KG, M_EARTH_KG, 2.0 * R_EARTH_M)
    assert math.isclose(v_mut, v_esc, rel_tol=1e-6)
    ek = impact_kinetic_energy(M_EARTH_KG, M_EARTH_KG, 1e4)
    assert math.isclose(ek, 0.5 * (0.5 * M_EARTH_KG) * 1e8, rel_tol=1e-9)


def test_unit_conversions_and_rejections():
    assert math.isclose(convert_mass(1.0, "M_earth", "kg"), M_EARTH_KG, rel_tol=1e-9)
    assert math.isclose(convert_length(1.0, "km", "m"), 1000.0)
    assert math.isclose(convert_speed(10.0, "km/s", "m/s"), 10000.0)
    with pytest.raises(ImpactTraceError) as exc:
        convert_mass(1.0, "parsecs", "kg")
    assert exc.value.envelope.error_code == ErrorCode.UNIT_ERROR


def test_profile_creation_and_seagen_placement():
    svc = ProfileService()
    earth = svc.create_from_template("earth_like", use_woma_solver=False)
    assert earth.total_mass.value == 1.0
    assert earth.radial_profile is not None
    assert earth.radial_profile.converged is True
    # Enclosed mass should match 1 M_earth closely
    assert math.isclose(earth.radial_profile.enclosed_mass_kg[-1], M_EARTH_KG, rel_tol=1e-3)

    # Test real SEAGen / particle placement
    parts = place_particles_seagen(earth.radial_profile, n_particles=400, seed=7)
    assert parts["positions"].shape[1] == 3
    assert math.isclose(float(np.sum(parts["masses"])), M_EARTH_KG, rel_tol=0.05)


def test_woma_real_hydrostatic_solver():
    svc = ProfileService()
    prof = svc.create_profile(
        ProfileCreateRequest(
            name="WoMa Earth Test",
            mass_earth=1.0,
            iron_core_fraction=0.30,
            silicate_mantle_fraction=0.70,
            core_eos="Til_iron",
            mantle_eos="Til_granite",
            use_woma_solver=True,
            num_profile_points=120,
        )
    )
    assert prof.radial_profile is not None
    assert prof.radial_profile.converged is True
    assert 5.5e6 < prof.radius.value < 7.5e6


def test_collision_configuration_com_momentum_and_role_preservation():
    svc = ProfileService()
    earth = svc.create_from_template("earth_like")
    mars = svc.create_from_template("mars_embryo")

    # Passing smaller body as target MUST preserve exact user Target/Impactor roles in 3D SPH
    cfg = build_collision_configuration(
        CollisionInputRequest(
            speed_value=1.2,
            speed_unit="v_esc_mut",
            impact_angle_deg=45.0,
            frame="center_of_mass",
        ),
        target=mars,
        impactor=earth,
    )
    assert cfg.kinematics.swapped_roles_for_target_ordering is False
    assert cfg.target.name == mars.name
    assert cfg.impactor.name == earth.name
    assert cfg.kinematics.mass_ratio_gamma > 1.0
    assert cfg.kinematics.canonical_gamma_le_1 is not None and cfg.kinematics.canonical_gamma_le_1 <= 1.0
    assert cfg.kinematics.keplerian_approach is True
    assert cfg.kinematics.time_to_contact_s is not None and cfg.kinematics.time_to_contact_s > 0.0
    assert math.isclose(cfg.kinematics.impact_parameter_b, math.sin(math.radians(45.0)), rel_tol=1e-6)
    # In COM frame, total linear momentum must be ~0
    p_norm = float(np.linalg.norm(cfg.kinematics.total_linear_momentum_kg_m_s))
    assert p_norm < 1e-6 * M_EARTH_KG

    # Verify Keplerian approach reaches contact (r_c = R_t + R_i) with requested b and v_c
    # via simple RK4 two-body integration!
    r_vec = np.asarray(cfg.kinematics.impactor_pos_m) - np.asarray(cfg.kinematics.target_pos_m)
    v_vec = np.asarray(cfg.kinematics.impactor_vel_m_s) - np.asarray(cfg.kinematics.target_vel_m_s)
    mu = G_SI * (cfg.kinematics.total_mass_earth * M_EARTH_KG)
    dt = cfg.kinematics.time_to_contact_s / 500.0
    for _ in range(500):
        def acc(pos):
            return -mu * pos / (np.linalg.norm(pos) ** 3)
        k1r, k1v = v_vec, acc(r_vec)
        k2r, k2v = v_vec + 0.5 * dt * k1v, acc(r_vec + 0.5 * dt * k1r)
        k3r, k3v = v_vec + 0.5 * dt * k2v, acc(r_vec + 0.5 * dt * k2r)
        k4r, k4v = v_vec + dt * k3v, acc(r_vec + dt * k3r)
        r_vec = r_vec + (dt / 6.0) * (k1r + 2 * k2r + 2 * k3r + k4r)
        v_vec = v_vec + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
    r_at_c = float(np.linalg.norm(r_vec))
    v_at_c = float(np.linalg.norm(v_vec))
    b_at_c = float(np.linalg.norm(np.cross(r_vec, v_vec)) / (r_at_c * v_at_c))
    assert math.isclose(r_at_c, cfg.kinematics.sum_radii_m, rel_tol=2e-3)
    assert math.isclose(v_at_c, cfg.kinematics.contact_speed_m_s, rel_tol=2e-3)
    assert math.isclose(b_at_c, cfg.kinematics.impact_parameter_b, abs_tol=2e-3)
