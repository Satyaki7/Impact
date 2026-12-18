"""Component 8: Result Normalisation Engine.

Converts ML predictions, SPH catalogue outcomes, analytic scaling laws, and
post-processed SPH snapshot analyses into a canonical NormalizedImpactResult
while strictly preserving method identity, provenance, units, frames, and
unavailable_fields.
"""

from __future__ import annotations

from typing import Any

from impacttrace.physics.diagnostics import compute_scalar_ml_diagnostics
from impacttrace.physics.formulas import estimate_rocky_radius_m
from impacttrace.schemas.collision import CollisionConfiguration
from impacttrace.schemas.common import ArtifactRef, MethodLabel, Quantity
from impacttrace.schemas.prediction import RawModelPrediction
from impacttrace.schemas.result import (
    DebrisResult,
    DiagnosticEntry,
    NormalizedImpactResult,
    RemnantResult,
)


def normalize_prediction_result(
    config: CollisionConfiguration,
    raw: RawModelPrediction,
) -> NormalizedImpactResult:
    """Normalize an ML, Catalogue, or Analytic prediction into NormalizedImpactResult."""
    remnants: list[RemnantResult] = []
    warnings = list(config.warnings) + list(raw.compatibility.warnings)

    # Largest remnant (LR)
    if raw.largest_remnant_mass_earth is not None and raw.largest_remnant_mass_earth > 0.0:
        z_fe = raw.largest_remnant_iron_fraction
        z_w = raw.largest_remnant_water_fraction or 0.0
        z_sil = (
            max(0.0, 1.0 - z_fe - z_w)
            if z_fe is not None
            else (max(0.0, 1.0 - z_w) if raw.largest_remnant_water_fraction is not None else None)
        )
        est_r = estimate_rocky_radius_m(
            raw.largest_remnant_mass_earth,
            iron_fraction=z_fe if z_fe is not None else 0.30,
            water_fraction=z_w,
        )
        remnants.append(
            RemnantResult(
                remnant_id="LR",
                label="Largest Remnant",
                mass=Quantity(
                    value=raw.largest_remnant_mass_earth,
                    unit="M_earth",
                    derivation=f"predicted:{raw.model_id}",
                ),
                estimated_radius=Quantity(
                    value=est_r,
                    unit="m",
                    derivation="analytic_zeng2016_estimate_from_remnant_mass",
                ),
                iron_mass_fraction=z_fe,
                silicate_mass_fraction=round(z_sil, 5) if z_sil is not None else None,
                water_mass_fraction=raw.largest_remnant_water_fraction,
                mass_interval_earth=raw.prediction_intervals.get("largest_remnant_mass_earth"),
                iron_interval=raw.prediction_intervals.get("largest_remnant_iron_fraction"),
            )
        )

    # Second-largest remnant (SLR)
    if raw.second_remnant_mass_earth is not None and raw.second_remnant_mass_earth > 0.0:
        z_fe2 = raw.second_remnant_iron_fraction
        z_w2 = raw.second_remnant_water_fraction or 0.0
        z_sil2 = (
            max(0.0, 1.0 - z_fe2 - z_w2)
            if z_fe2 is not None
            else (max(0.0, 1.0 - z_w2) if raw.second_remnant_water_fraction is not None else None)
        )
        est_r2 = estimate_rocky_radius_m(
            raw.second_remnant_mass_earth,
            iron_fraction=z_fe2 if z_fe2 is not None else 0.30,
            water_fraction=z_w2,
        )
        remnants.append(
            RemnantResult(
                remnant_id="SLR",
                label="Second-Largest Remnant",
                mass=Quantity(
                    value=raw.second_remnant_mass_earth,
                    unit="M_earth",
                    derivation=f"predicted:{raw.model_id}",
                ),
                estimated_radius=Quantity(
                    value=est_r2,
                    unit="m",
                    derivation="analytic_zeng2016_estimate_from_remnant_mass",
                ),
                iron_mass_fraction=z_fe2,
                silicate_mass_fraction=round(z_sil2, 5) if z_sil2 is not None else None,
                water_mass_fraction=raw.second_remnant_water_fraction,
                mass_interval_earth=raw.prediction_intervals.get("second_remnant_mass_earth"),
                iron_interval=raw.prediction_intervals.get("second_remnant_iron_fraction"),
            )
        )

    # Debris accounting
    debris: DebrisResult | None = None
    if raw.debris_mass_earth is not None:
        m_tot = config.kinematics.total_mass_earth
        debris_frac = raw.debris_mass_earth / max(m_tot, 1e-12)
        # Note: a debris disk / satellite formation is NEVER guaranteed by a scalar classifier
        disk_cand = (
            len(remnants) >= 1
            and 0.005 <= debris_frac <= 0.35
            and 0.35 <= config.kinematics.impact_parameter_b <= 0.85
            and 1.0 <= config.kinematics.normalized_impact_velocity <= 2.5
        )
        debris = DebrisResult(
            total_mass=Quantity(
                value=raw.debris_mass_earth,
                unit="M_earth",
                derivation="inferred:M_total - sum(M_remnants)",
            ),
            disk_candidate=disk_cand,
            disk_note=(
                "Oblique low-to-moderate-velocity impact with measurable ejecta may produce a "
                "circumplanetary debris disk; actual satellite formation requires dedicated SPH + disk evolution."
                if disk_cand
                else "Scalar model does not resolve bound vs. escaping debris orbits."
            ),
        )

    # Initial iron mass for iron-budget diagnostic
    init_fe_mass = (
        config.kinematics.target_mass_earth * config.target.iron_core_fraction
        + config.kinematics.impactor_mass_earth * config.impactor.iron_core_fraction
    )

    diagnostics, unavailable = compute_scalar_ml_diagnostics(
        initial_total_mass_earth=config.kinematics.total_mass_earth,
        initial_iron_mass_earth=init_fe_mass,
        remnants=remnants,
        debris=debris,
        frame=config.frame,
    )

    if raw.largest_remnant_iron_fraction is None and len(remnants) > 0:
        unavailable.append("remnant_iron_fraction")
    if raw.largest_remnant_water_fraction is None:
        unavailable.append("remnant_water_fraction")

    return NormalizedImpactResult(
        method=raw.method,
        collision_regime=raw.collision_regime,
        class_probabilities=raw.class_probabilities,
        provenance={
            "model_id": raw.model_id,
            "model_version": raw.model_version,
            "config_hash": config.config_hash,
            "raw_extra": raw.raw_extra,
        },
        frame=config.frame,
        remnants=remnants,
        debris=debris,
        diagnostics=diagnostics,
        unavailable_fields=sorted(set(unavailable)),
        applicability_status=raw.compatibility.status,
        applicability_summary=raw.compatibility.model_dump(),
        uncertainty_summary={
            "note": raw.uncertainty_note,
            "prediction_intervals": raw.prediction_intervals,
        },
        warnings=warnings,
    )


def normalize_sph_postprocessed_result(
    collision_regime: str,
    remnants: list[RemnantResult],
    debris: DebrisResult | None,
    diagnostics: dict[str, DiagnosticEntry],
    unavailable_fields: list[str],
    provenance: dict[str, Any],
    analysis_time_s: float | None = None,
    frame: str = "center_of_mass",
    artifacts: list[ArtifactRef] | None = None,
    warnings: list[str] | None = None,
) -> NormalizedImpactResult:
    """Normalize an actual post-processed SPH snapshot result."""
    return NormalizedImpactResult(
        method=MethodLabel.SPH_POSTPROCESSED,
        collision_regime=collision_regime,
        provenance=provenance,
        frame=frame,
        analysis_time=(
            Quantity(value=analysis_time_s, unit="s", derivation="snapshot_header_time")
            if analysis_time_s is not None
            else None
        ),
        remnants=remnants,
        debris=debris,
        diagnostics=diagnostics,
        unavailable_fields=sorted(set(unavailable_fields)),
        uncertainty_summary={
            "note": (
                "Derived directly from SPH particle snapshot via iterative gravitational binding. "
                "Remnant boundaries depend on analysis time and binding threshold."
            )
        },
        warnings=warnings or [],
        artifacts=artifacts or [],
    )
