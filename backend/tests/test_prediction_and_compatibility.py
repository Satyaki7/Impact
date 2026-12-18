"""Tests for Components 4 (Prediction + Compatibility Layer) and 8 (Normalization)."""

from __future__ import annotations

import pytest

from impacttrace.collision.engine import build_collision_configuration
from impacttrace.normalization.normalizer import normalize_prediction_result
from impacttrace.prediction.compatibility import evaluate_compatibility
from impacttrace.prediction.engine import prediction_engine
from impacttrace.prediction.registry import MODEL_REGISTRY
from impacttrace.profiles.service import ProfileService
from impacttrace.schemas.collision import CollisionInputRequest
from impacttrace.schemas.common import ApplicabilityStatus, ErrorCode, ImpactTraceError, MethodLabel
from impacttrace.schemas.planet import ProfileCreateRequest


def test_dou_datasetL_prediction_and_honest_diagnostics():
    svc = ProfileService()
    earth = svc.create_from_template("earth_like")
    mars = svc.create_from_template("mars_embryo")
    cfg = build_collision_configuration(
        CollisionInputRequest(
            speed_value=1.2,
            speed_unit="v_esc_mut",
            impact_angle_deg=45.0,
        ),
        target=earth,
        impactor=mars,
    )
    raw = prediction_engine.predict(cfg, preferred_model_id="dou_datasetL_v1")
    assert raw.model_id == "dou_datasetL_v1"
    assert raw.largest_remnant_mass_earth is not None and raw.largest_remnant_mass_earth > 0.5
    assert raw.largest_remnant_iron_fraction is not None

    norm = normalize_prediction_result(cfg, raw)
    assert norm.method == MethodLabel.ML
    # Crucial scientific integrity check: scalar ML must NEVER claim energy/momentum conservation
    assert norm.diagnostics["energy_conservation"].status == "unavailable"
    assert norm.diagnostics["angular_momentum_conservation"].status == "unavailable"
    assert "total_energy_conservation" in norm.unavailable_fields


def test_compatibility_refuses_silent_water_drop_and_routes_to_shard():
    svc = ProfileService()
    ocean1 = svc.create_from_template("water_rich")
    ocean2 = svc.create_from_template("water_rich")
    cfg = build_collision_configuration(
        CollisionInputRequest(
            speed_value=1.8,
            speed_unit="v_esc_mut",
            impact_angle_deg=30.0,
        ),
        target=ocean1,
        impactor=ocean2,
    )

    # Dou Dataset L MUST reject water-rich planets explicitly
    rep_dou = evaluate_compatibility(cfg, MODEL_REGISTRY["dou_datasetL_v1"])
    assert rep_dou.status == ApplicabilityStatus.UNSUPPORTED
    assert "shard_catalogue_v1" in rep_dou.recommended_alternatives

    with pytest.raises(ImpactTraceError) as exc:
        prediction_engine.predict(cfg, preferred_model_id="dou_datasetL_v1")
    assert exc.value.envelope.error_code == ErrorCode.MODEL_INPUT_UNSUPPORTED

    # Auto-selection routes to SHARD 6D water-aware SPH catalogue
    raw = prediction_engine.predict(cfg, preferred_model_id=None)
    assert raw.model_id == "shard_catalogue_v1"
    assert raw.method == MethodLabel.CATALOGUE
    assert raw.largest_remnant_water_fraction is not None


def test_compatibility_refuses_silent_spin_drop_and_routes_to_datasetS():
    svc = ProfileService()
    spinning = svc.create_profile(
        ProfileCreateRequest(
            name="Fast Spinner",
            mass_earth=1.0,
            iron_core_fraction=0.30,
            silicate_mantle_fraction=0.70,
            spin_fraction_critical=0.5,
        )
    )
    mars = svc.create_from_template("mars_embryo")
    cfg = build_collision_configuration(
        CollisionInputRequest(speed_value=2.0, speed_unit="v_esc_mut", impact_angle_deg=35.0),
        target=spinning,
        impactor=mars,
    )

    rep_l = evaluate_compatibility(cfg, MODEL_REGISTRY["dou_datasetL_v1"])
    assert rep_l.status == ApplicabilityStatus.UNSUPPORTED
    assert "dou_datasetS_v1" in rep_l.recommended_alternatives

    raw = prediction_engine.predict(cfg, preferred_model_id=None)
    assert raw.model_id == "dou_datasetS_v1"


def test_collresolve_ls2012_analytic_baseline():
    svc = ProfileService()
    earth = svc.create_from_template("earth_like")
    mars = svc.create_from_template("mars_embryo")
    cfg = build_collision_configuration(
        CollisionInputRequest(speed_value=5.0, speed_unit="v_esc_mut", impact_angle_deg=15.0),
        target=earth,
        impactor=mars,
    )
    raw = prediction_engine.predict(cfg, preferred_model_id="collresolve_ls2012_v1")
    assert raw.method == MethodLabel.ANALYTIC
    assert raw.largest_remnant_mass_earth is not None
