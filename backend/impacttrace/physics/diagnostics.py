"""Cross-cutting Conservation and Physics Diagnostics Service.

Strictly distinguishes what can be computed from:
- Scalar ML predictions (only partial mass / iron budgets; NEVER energy or angular momentum)
- Catalogue outcomes
- Full SPH particle snapshots (mass, linear momentum, angular momentum, kinetic + internal + potential energy)
"""

from __future__ import annotations

import math

from impacttrace.schemas.result import DebrisResult, DiagnosticEntry, RemnantResult


def compute_scalar_ml_diagnostics(
    initial_total_mass_earth: float,
    initial_iron_mass_earth: float | None,
    remnants: list[RemnantResult],
    debris: DebrisResult | None,
    frame: str = "center_of_mass",
) -> tuple[dict[str, DiagnosticEntry], list[str]]:
    """Compute honest diagnostics for scalar ML / catalogue predictions."""
    diagnostics: dict[str, DiagnosticEntry] = {}
    unavailable: list[str] = [
        "linear_momentum_conservation",
        "angular_momentum_conservation",
        "total_energy_conservation",
        "thermal_internal_energy_budget",
        "remnant_3d_velocities",
        "debris_orbital_elements",
    ]

    remnant_mass_sum = sum(r.mass.value for r in remnants)
    debris_mass = debris.total_mass.value if debris is not None else 0.0
    final_mass_accounted = remnant_mass_sum + debris_mass
    mass_residual = final_mass_accounted - initial_total_mass_earth
    rel_err = (
        abs(mass_residual) / initial_total_mass_earth
        if initial_total_mass_earth > 0
        else None
    )

    if remnant_mass_sum > initial_total_mass_earth * 1.02:
        mass_status = "invalid"
        mass_note = (
            "Predicted remnant masses exceed total initial mass by >2%; "
            "indicates ML regression inconsistency."
        )
    elif debris is not None:
        mass_status = "approximate"
        mass_note = (
            "Debris mass is inferred as M_total - sum(M_remnants) because the ML model "
            "does not independently predict unbound debris."
        )
    else:
        mass_status = "approximate"
        mass_note = "Partial mass accounting over predicted surviving remnants only."

    diagnostics["mass_budget"] = DiagnosticEntry(
        quantity="total_mass",
        status=mass_status,
        formula="M_remnants + M_debris_inferred - M_initial",
        frame=frame,
        initial_value=round(initial_total_mass_earth, 6),
        final_value=round(final_mass_accounted, 6),
        residual=round(mass_residual, 6),
        relative_error=round(rel_err, 6) if rel_err is not None else None,
        unit="M_earth",
        note=mass_note,
    )

    # Iron mass consistency check where iron fractions are available
    if initial_iron_mass_earth is not None and all(
        r.iron_mass_fraction is not None for r in remnants
    ):
        remnant_iron = sum(
            r.mass.value * (r.iron_mass_fraction or 0.0) for r in remnants
        )
        iron_excess = remnant_iron - initial_iron_mass_earth
        iron_status = (
            "invalid"
            if remnant_iron > initial_iron_mass_earth * 1.05
            else "approximate"
        )
        diagnostics["iron_mass_budget"] = DiagnosticEntry(
            quantity="iron_mass",
            status=iron_status,
            formula="sum(M_remnant * Z_Fe_remnant) <= M_Fe_initial",
            frame=frame,
            initial_value=round(initial_iron_mass_earth, 6),
            final_value=round(remnant_iron, 6),
            residual=round(iron_excess, 6),
            relative_error=(
                round(abs(iron_excess) / initial_iron_mass_earth, 6)
                if initial_iron_mass_earth > 0
                else None
            ),
            unit="M_earth",
            note=(
                "Checks that iron retained in surviving remnants does not exceed initial iron mass. "
                "Debris iron content is not independently predicted by this model."
            ),
        )
    else:
        diagnostics["iron_mass_budget"] = DiagnosticEntry(
            quantity="iron_mass",
            status="unavailable",
            note="Model does not provide iron fractions for all remnants or initial bodies.",
        )

    # Explicitly mark energy and momentum conservation as UNAVAILABLE for scalar ML
    diagnostics["energy_conservation"] = DiagnosticEntry(
        quantity="total_energy",
        status="unavailable",
        frame=frame,
        note=(
            "Cannot be verified from scalar ML remnant predictions: post-impact kinetic, "
            "gravitational potential, and internal thermal energies are not predicted."
        ),
    )
    diagnostics["linear_momentum_conservation"] = DiagnosticEntry(
        quantity="linear_momentum",
        status="unavailable",
        frame=frame,
        note="Post-impact 3D velocities of remnants and debris are not provided by this model.",
    )
    diagnostics["angular_momentum_conservation"] = DiagnosticEntry(
        quantity="angular_momentum",
        status="unavailable",
        frame=frame,
        note="Post-impact orbital and spin angular momenta are not provided by this model.",
    )

    return diagnostics, unavailable


def compute_sph_conservation_diagnostics(
    initial_mass_kg: float | None,
    final_mass_kg: float,
    initial_momentum_norm: float | None,
    final_momentum_norm: float,
    initial_ang_mom_norm: float | None,
    final_ang_mom_norm: float,
    kinetic_energy_j: float,
    internal_energy_j: float | None,
    potential_energy_j: float | None,
    frame: str = "center_of_mass",
    requested_mass_kg: float | None = None,
    initial_total_energy_j: float | None = None,
) -> tuple[dict[str, DiagnosticEntry], list[str]]:
    """Compute complete conservation and energy ledger from actual SPH particle states.

    Explicitly separates IC packing error (`ic_mass_error` vs requested profile mass)
    from solver mass conservation (`mass_conservation` between t=0 and t=t_end).
    """
    diagnostics: dict[str, DiagnosticEntry] = {}
    unavailable: list[str] = []

    if requested_mass_kg is not None and requested_mass_kg > 0 and initial_mass_kg is not None:
        ic_res = initial_mass_kg - requested_mass_kg
        ic_rel = abs(ic_res) / requested_mass_kg
        diagnostics["ic_mass_accuracy"] = DiagnosticEntry(
            quantity="ic_total_mass",
            status="computed",
            formula="sum(m_i)_IC - M_requested",
            frame=frame,
            initial_value=requested_mass_kg,
            final_value=initial_mass_kg,
            residual=ic_res,
            relative_error=ic_rel,
            unit="kg",
            note=(
                f"Initial-condition particle mass error relative to requested bodies: "
                f"{ic_rel:.3e} ({ic_res / 5.9722e24:+.6f} M_earth)."
            ),
        )

    if initial_mass_kg is not None and initial_mass_kg > 0:
        res_m = final_mass_kg - initial_mass_kg
        rel_m = abs(res_m) / initial_mass_kg
        diagnostics["mass_conservation"] = DiagnosticEntry(
            quantity="total_mass",
            status="computed",
            formula="sum(m_i)_final - sum(m_i)_initial",
            frame=frame,
            initial_value=initial_mass_kg,
            final_value=final_mass_kg,
            residual=res_m,
            relative_error=rel_m,
            unit="kg",
            note=f"Direct particle sum drift from t=0 to final snapshot: |dM/M0| = {rel_m:.3e}.",
        )
    else:
        diagnostics["mass_conservation"] = DiagnosticEntry(
            quantity="total_mass",
            status="computed",
            formula="sum(m_i)_snapshot",
            frame=frame,
            final_value=final_mass_kg,
            unit="kg",
            note="Single-snapshot total particle mass (no initial reference snapshot provided).",
        )

    p_res = (
        final_momentum_norm - initial_momentum_norm
        if initial_momentum_norm is not None
        else None
    )
    diagnostics["linear_momentum"] = DiagnosticEntry(
        quantity="linear_momentum_norm",
        status="computed",
        formula="|sum(m_i * v_i)|",
        frame=frame,
        initial_value=initial_momentum_norm,
        final_value=final_momentum_norm,
        residual=p_res,
        unit="kg m s^-1",
        note=(
            f"Final |P|={final_momentum_norm:.3e} kg m/s"
            + (f" (initial |P0|={initial_momentum_norm:.3e})." if initial_momentum_norm is not None else ".")
        ),
    )

    l_res = (
        final_ang_mom_norm - initial_ang_mom_norm
        if initial_ang_mom_norm is not None
        else None
    )
    l_rel = (
        abs(l_res) / max(initial_ang_mom_norm, 1.0)
        if (l_res is not None and initial_ang_mom_norm is not None and initial_ang_mom_norm > 1e-12)
        else None
    )
    diagnostics["angular_momentum"] = DiagnosticEntry(
        quantity="angular_momentum_norm",
        status="computed",
        formula="|sum(r_i x m_i v_i)|",
        frame=frame,
        initial_value=initial_ang_mom_norm,
        final_value=final_ang_mom_norm,
        residual=l_res,
        relative_error=l_rel,
        unit="kg m^2 s^-1",
        note=(
            f"Final |L|={final_ang_mom_norm:.3e} kg m^2/s"
            + (f" (|dL/L0|={l_rel:.3e})." if l_rel is not None else ".")
        ),
    )

    if internal_energy_j is not None and potential_energy_j is not None:
        total_e = kinetic_energy_j + internal_energy_j + potential_energy_j
        e_res = (
            total_e - initial_total_energy_j
            if initial_total_energy_j is not None
            else None
        )
        e_rel = (
            abs(e_res) / max(abs(initial_total_energy_j), 1.0)
            if (e_res is not None and initial_total_energy_j is not None)
            else None
        )
        diagnostics["total_energy"] = DiagnosticEntry(
            quantity="total_energy",
            status="approximate" if not math.isfinite(total_e) else "computed",
            formula="K + U_internal + W_grav",
            frame=frame,
            initial_value=initial_total_energy_j,
            final_value=total_e,
            residual=e_res,
            relative_error=e_rel,
            unit="J",
            note=(
                f"K={kinetic_energy_j:.3e} J, U_int={internal_energy_j:.3e} J, "
                f"W_grav={potential_energy_j:.3e} J"
                + (f", |dE/E0|={e_rel:.4%}" if e_rel is not None else " (softened self-gravity).")
            ),
        )
    else:
        unavailable.append("total_energy_budget")
        diagnostics["total_energy"] = DiagnosticEntry(
            quantity="total_energy",
            status="unavailable",
            frame=frame,
            note="Snapshot missing internal energy or gravitational potential fields.",
        )

    return diagnostics, unavailable
