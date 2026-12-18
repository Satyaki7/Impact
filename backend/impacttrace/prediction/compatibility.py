"""Dedicated Model Input Compatibility and Transformation Layer (Component 4).

Pipeline:
Complete Body Profiles + Collision Setup
 -> Canonical physical state
 -> Unit & convention conversion
 -> Documented derived features
 -> Model-specific input contract
 -> Range + feature support + unrepresented physics check
 -> Decision: supported / limited / unsupported (with recommended alternatives)

NEVER silently discards water content, spin, or core-fraction mismatch.
"""

from __future__ import annotations

from impacttrace.prediction.registry import MODEL_REGISTRY
from impacttrace.schemas.collision import CollisionConfiguration
from impacttrace.schemas.common import ApplicabilityStatus
from impacttrace.schemas.prediction import CompatibilityReport, ModelCard, TransformationStep


def evaluate_compatibility(
    config: CollisionConfiguration,
    model_card: ModelCard,
) -> CompatibilityReport:
    """Evaluate whether a canonical CollisionConfiguration is compatible with a ModelCard."""
    kin = config.kinematics
    tar = config.target
    imp = config.impactor

    transformations: list[TransformationStep] = []
    mapped: dict[str, float] = {}
    range_checks: dict[str, str] = {}
    unrepresented: list[str] = []
    warnings: list[str] = []
    rejections: list[str] = []
    alternatives: list[str] = []

    # Step 0: Canonicalize M_tar >= M_imp inside the ML compatibility layer only
    # (Physical SPH geometry preserves the user's exact target/impactor roles.)
    role_swapped = False
    eff_tar = tar
    eff_imp = imp
    eff_m_tar = kin.target_mass_earth
    eff_m_imp = kin.impactor_mass_earth
    eff_gamma = kin.mass_ratio_gamma

    if eff_m_imp > eff_m_tar:
        eff_tar, eff_imp = imp, tar
        eff_m_tar, eff_m_imp = eff_m_imp, eff_m_tar
        eff_gamma = eff_m_imp / eff_m_tar
        role_swapped = True
        transformations.append(
            TransformationStep(
                step="canonical_role_ordering",
                input_name=f"target={tar.name} ({kin.target_mass_earth:.4g} M_e), impactor={imp.name} ({kin.impactor_mass_earth:.4g} M_e)",
                output_name=f"ML M_tar={eff_m_tar:.4g} M_e, gamma={eff_gamma:.4g}",
                equation_or_rule="ML datasets require M_tar >= M_imp (gamma = min/max <= 1); two-body collision outcome is invariant under body label swap",
                value=round(float(eff_gamma), 6),
            )
        )
        warnings.append(
            f"Canonicalized ML roles (M_tar={eff_m_tar:.3f} M_e >= M_imp={eff_m_imp:.3f} M_e, gamma={eff_gamma:.3f}) "
            "while preserving user Target/Impactor ordering in 3D SPH simulations."
        )

    # Step 1: Map canonical physical state to model-specific features with trace
    feature_sources: dict[str, tuple[float, str, str]] = {
        "M_tar": (eff_m_tar, "canonical_target.total_mass", "Canonical larger-body mass in M_earth"),
        "M_tot": (kin.total_mass_earth, "target+impactor mass", "M_tar + M_imp [M_earth]"),
        "gamma": (eff_gamma, "M_small / M_large", "gamma = M_imp_canonical / M_tar_canonical <= 1"),
        "b": (kin.impact_parameter_b, "impact_parameter_b", "b = sin(alpha) under contact geometry"),
        "impact_angle_deg": (kin.impact_angle_deg, "impact_angle_deg", "alpha = arcsin(b) [deg]"),
        "v_mutual": (
            kin.normalized_impact_velocity,
            "contact_speed / v_esc_mut",
            "v_contact / sqrt(2 G (M1+M2) / (R1+R2))",
        ),
        "ztarg": (eff_tar.iron_core_fraction, "canonical_target.iron_core_fraction", "Core mass fraction [0, 1]"),
        "zimp": (eff_imp.iron_core_fraction, "canonical_impactor.iron_core_fraction", "Core mass fraction [0, 1]"),
        "spin_speed": (
            eff_tar.spin_fraction_critical,
            "canonical_target.spin_fraction_critical",
            "omega_target / omega_crit",
        ),
        "wft_pct": (
            eff_tar.water_mass_fraction * 100.0,
            "canonical_target.water_mass_fraction",
            "water_mass_fraction * 100 [%]",
        ),
        "wfp_pct": (
            eff_imp.water_mass_fraction * 100.0,
            "canonical_impactor.water_mass_fraction",
            "water_mass_fraction * 100 [%]",
        ),
    }

    for feat in model_card.required_features:
        if feat not in feature_sources:
            continue
        val, src_name, eq = feature_sources[feat]
        mapped[feat] = float(val)
        transformations.append(
            TransformationStep(
                step="feature_mapping",
                input_name=src_name,
                output_name=feat,
                equation_or_rule=eq,
                value=round(float(val), 6),
            )
        )

    # Step 2: Check unrepresented / unsupported physical properties (NEVER silently drop)
    phys = model_card.supported_physics
    max_water = max(eff_tar.water_mass_fraction, eff_imp.water_mass_fraction)
    if max_water > phys.get("max_water_fraction", 0.01):
        unrepresented.append(
            f"Water content ({max_water * 100:.1f}%) is outside {model_card.model_id} physical scope."
        )
        if not phys.get("water_allowed", False):
            rejections.append(
                f"Model '{model_card.model_id}' is trained only on dry rocky bodies and cannot represent "
                f"water-rich planets ({max_water * 100:.1f}% H2O). Refusing silent dry-planet substitution."
            )
            if "shard_catalogue_v1" != model_card.model_id:
                alternatives.append("shard_catalogue_v1")
            alternatives.append("sph_simulation (SWIFT + AQUA/Tillotson water EOS)")

    max_spin = max(eff_tar.spin_fraction_critical, eff_imp.spin_fraction_critical)
    if max_spin > phys.get("max_spin_fraction", 0.05):
        unrepresented.append(
            f"Pre-impact rotation ({max_spin:.2f} omega_crit) exceeds {model_card.model_id} scope."
        )
        if not phys.get("spin_allowed", False):
            rejections.append(
                f"Model '{model_card.model_id}' assumes non-rotating bodies; target/impactor spin "
                f"({max_spin:.2f} omega_crit) cannot be silently discarded."
            )
            if "dou_datasetS_v1" != model_card.model_id:
                alternatives.append("dou_datasetS_v1")
            alternatives.append("sph_simulation (WoMa SpinPlanet + SWIFT)")
    elif phys.get("spin_allowed", False) and eff_imp.spin_fraction_critical > 0.05:
        warnings.append(
            f"Impactor spin ({eff_imp.spin_fraction_critical:.2f} omega_crit) is not represented in "
            f"{model_card.model_id} (which varies target spin only)."
        )

    if "iron_core_range" in phys:
        lo_fe, hi_fe = phys["iron_core_range"]
        if not (lo_fe <= eff_tar.iron_core_fraction <= hi_fe) or not (
            lo_fe <= eff_imp.iron_core_fraction <= hi_fe
        ):
            unrepresented.append(
                f"Initial iron fractions (target={eff_tar.iron_core_fraction:.2f}, impactor={eff_imp.iron_core_fraction:.2f}) "
                f"fall outside {model_card.model_id} training core range [{lo_fe:.2f}, {hi_fe:.2f}]."
            )
            if "fixed_iron_assumption" in phys:
                rejections.append(
                    f"Model '{model_card.model_id}' assumes fixed initial Z_Fe={phys['fixed_iron_assumption']:.2f}. "
                    f"Provided iron fractions ({eff_tar.iron_core_fraction:.2f}, {eff_imp.iron_core_fraction:.2f}) "
                    "would be silently misrepresented."
                )
                if 0.28 <= eff_tar.iron_core_fraction <= 0.52 and 0.28 <= eff_imp.iron_core_fraction <= 0.52:
                    alternatives.append("dou_datasetC_v1")
                alternatives.append("collresolve_ls2012_v1")
                alternatives.append("sph_simulation (SWIFT + ANEOS iron/forsterite)")

    if max(eff_tar.atmosphere_mass_fraction, eff_imp.atmosphere_mass_fraction) > 0.01:
        unrepresented.append("Atmospheric envelope is not represented by rocky/water collision models.")
        rejections.append(
            "Atmospheric mass loss requires a dedicated H/He envelope SPH simulation (SWIFT + HM80_HHe)."
        )
        alternatives.append("sph_simulation (SWIFT + HM80_HHe)")

    # Step 3: Check feature training ranges
    severe_ood = False
    mild_ood = False
    for feat, f_range in model_card.feature_ranges.items():
        val = mapped[feat]
        below = val <= f_range.min_val if f_range.strict_min else val < f_range.min_val
        above = val >= f_range.max_val if f_range.strict_max else val > f_range.max_val

        if not below and not above:
            range_checks[feat] = "in_domain"
        else:
            # Allow slight boundary warning for head-on b <= 0.1 in Dou L (datasetL has b=0 rows, TPOT filtered b>0.1)
            if model_card.model_id == "dou_datasetL_v1" and feat == "b" and 0.0 <= val <= 0.1:
                range_checks[feat] = "boundary_limited"
                mild_ood = True
                warnings.append(
                    f"Impact parameter b={val:.3f} is below the b > 0.1 training filter of dou_datasetL_v1; "
                    "prediction is extrapolated at the head-on boundary."
                )
            else:
                range_checks[feat] = "out_of_domain"
                severe_ood = True
                rejections.append(
                    f"Feature '{feat}'={val:.4g} {f_range.unit} is outside {model_card.model_id} "
                    f"training range [{f_range.min_val}, {f_range.max_val}] {f_range.unit}."
                )

    if not model_card.is_available:
        rejections.append(f"Model '{model_card.model_id}' artifacts/data are unavailable: {model_card.availability_note}")

    if rejections or severe_ood:
        status = ApplicabilityStatus.UNSUPPORTED
        if not alternatives and model_card.model_id != "collresolve_ls2012_v1":
            alternatives.append("collresolve_ls2012_v1")
            alternatives.append("sph_simulation")
    elif mild_ood or warnings or unrepresented:
        status = ApplicabilityStatus.LIMITED
    else:
        status = ApplicabilityStatus.SUPPORTED

    # Deduplicate alternatives
    dedup_alts = list(dict.fromkeys(alternatives))

    return CompatibilityReport(
        model_id=model_card.model_id,
        status=status,
        mapped_features=mapped,
        feature_order=list(model_card.required_features),
        transformations=transformations,
        range_checks=range_checks,
        unrepresented_properties=unrepresented,
        warnings=warnings,
        rejection_reasons=rejections,
        recommended_alternatives=dedup_alts,
    )


def select_best_compatible_model(
    config: CollisionConfiguration,
    preferred_model_id: str | None = None,
) -> tuple[ModelCard, CompatibilityReport, list[CompatibilityReport]]:
    """Evaluate all registered models and choose the highest-priority compatible one."""
    if preferred_model_id is not None:
        card = MODEL_REGISTRY.get(preferred_model_id)
        if card is None:
            raise ValueError(f"Unknown model_id '{preferred_model_id}'")
        report = evaluate_compatibility(config, card)
        return card, report, [report]

    # Priority order: specialized water/spin/composition models -> primary Dou L -> analytic baseline
    priority = [
        "shard_catalogue_v1" if max(config.target.water_mass_fraction, config.impactor.water_mass_fraction) > 0.01 else "dou_datasetL_v1",
        "dou_datasetS_v1",
        "dou_datasetC_v1",
        "dou_datasetL_v1",
        "shard_catalogue_v1",
        "collresolve_ls2012_v1",
    ]
    seen: list[str] = []
    for mid in priority:
        if mid not in seen and mid in MODEL_REGISTRY:
            seen.append(mid)

    reports = [evaluate_compatibility(config, MODEL_REGISTRY[mid]) for mid in seen]

    for rep in reports:
        if rep.status == ApplicabilityStatus.SUPPORTED:
            return MODEL_REGISTRY[rep.model_id], rep, reports
    for rep in reports:
        if rep.status == ApplicabilityStatus.LIMITED:
            return MODEL_REGISTRY[rep.model_id], rep, reports

    # Fallback: return primary report (which will be UNSUPPORTED and rejected cleanly)
    return MODEL_REGISTRY[reports[0].model_id], reports[0], reports
