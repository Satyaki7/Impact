"""Component 2: Planet Profile & Composition Service."""

from __future__ import annotations

import math
from uuid import UUID

import numpy as np

from impacttrace.physics.constants import M_EARTH_KG
from impacttrace.physics.formulas import (
    critical_spin_rate,
    escape_velocity,
    mean_density,
    surface_gravity,
)
from impacttrace.profiles.eos_registry import get_eos
from impacttrace.profiles.templates import get_template, list_templates
from impacttrace.profiles.woma_adapter import (
    generate_analytic_layered_profile,
    generate_woma_hydrostatic_profile,
)
from impacttrace.schemas.common import ErrorCode, ImpactTraceError, Quantity
from impacttrace.schemas.planet import BodyProfile, PlanetTemplate, ProfileCreateRequest


class ProfileService:
    """Creates, validates, and stores versioned planetary body profiles."""

    def __init__(self) -> None:
        """Init.
        """
        self._profiles: dict[UUID, BodyProfile] = {}
        self._hydrostatic_cache: dict[tuple, tuple[float, list, object, float, list[str]]] = {}

    def list_templates(self) -> list[PlanetTemplate]:
        """Return all predefined planetary body templates with observed and modeled provenance.

        Returns:
            List of `PlanetTemplate` schemas.
        """
        return list_templates()

    def create_from_template(
        self, template_id: str, use_woma_solver: bool = True
    ) -> BodyProfile:
        """Instantiate a documented planet template into a hydrostatic `BodyProfile`.

        Args:
            template_id: Canonical template ID (e.g., `earth`, `theia`, `mercury`) or legacy alias.
            use_woma_solver: If True, solve 1- and 2-layer interiors with vendored WoMa when applicable.

        Returns:
            Constructed `BodyProfile` stored in the in-memory profile registry.

        Raises:
            ImpactTraceError: If `template_id` does not match any registered template.
        """
        tpl = get_template(template_id)
        if tpl is None:
            raise ImpactTraceError(
                ErrorCode.INVALID_INPUT,
                f"Unknown planet template '{template_id}'.",
                field_paths=["template_id"],
                context={"available_templates": [t.template_id for t in list_templates()]},
            )
        req = tpl.request.model_copy(update={"use_woma_solver": use_woma_solver})
        profile = self.create_profile(req)
        profile.archetype_note = tpl.archetype_disclaimer
        return profile

    def create_profile(self, req: ProfileCreateRequest) -> BodyProfile:
        """Build and validate a custom differentiated planetary body from user-specified mass and composition.

        Args:
            req: Validated `ProfileCreateRequest` specifying mass, layer fractions, spin, and EOS choices.

        Returns:
            Hydrostatic `BodyProfile` with computed radius, density, gravity, escape velocity, and radial profile.
        """
        total_frac = (
            req.iron_core_fraction
            + req.silicate_mantle_fraction
            + req.water_mass_fraction
            + req.atmosphere_mass_fraction
        )
        if abs(total_frac - 1.0) > 1e-3:
            raise ImpactTraceError(
                ErrorCode.INVALID_INPUT,
                f"Composition mass fractions must sum to 1.0 (got {total_frac:.4f}).",
                field_paths=[
                    "iron_core_fraction",
                    "silicate_mantle_fraction",
                    "water_mass_fraction",
                    "atmosphere_mass_fraction",
                ],
            )

        for eos_field, eos_id in [
            ("core_eos", req.core_eos),
            ("mantle_eos", req.mantle_eos),
            ("water_eos", req.water_eos),
        ]:
            if get_eos(eos_id) is None:
                raise ImpactTraceError(
                    ErrorCode.INVALID_INPUT,
                    f"Unknown EOS '{eos_id}' for '{eos_field}'.",
                    field_paths=[eos_field],
                )

        cache_key = (
            round(req.mass_earth, 6),
            round(req.iron_core_fraction, 5),
            round(req.silicate_mantle_fraction, 5),
            round(req.water_mass_fraction, 5),
            round(req.atmosphere_mass_fraction, 5),
            req.core_eos,
            req.mantle_eos,
            req.water_eos,
            round(req.surface_temperature_k, 1),
            int(req.num_profile_points),
            bool(req.use_woma_solver),
        )
        cached = self._hydrostatic_cache.get(cache_key)
        if cached is not None:
            radius_m, layers_c, radial_profile_c, i_mr2, warnings_c = cached
            layers = [l.model_copy(deep=True) for l in layers_c]
            radial_profile = radial_profile_c.model_copy(deep=True)
            warnings = list(warnings_c)
        else:
            if req.use_woma_solver:
                radius_m, layers, radial_profile, i_mr2, warnings = (
                    generate_woma_hydrostatic_profile(req)
                )
            else:
                radius_m, layers, radial_profile, i_mr2, warnings = (
                    generate_analytic_layered_profile(req)
                )
            self._hydrostatic_cache[cache_key] = (
                radius_m,
                [l.model_copy(deep=True) for l in layers],
                radial_profile.model_copy(deep=True),
                i_mr2,
                list(warnings),
            )

        mass_kg = req.mass_earth * M_EARTH_KG
        rho = mean_density(mass_kg, radius_m)
        grav = surface_gravity(mass_kg, radius_m)
        v_esc = escape_velocity(mass_kg, radius_m)
        omega_crit = critical_spin_rate(mass_kg, radius_m)

        axis = np.asarray(req.rotation_axis, dtype=float)
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm <= 0.0:
            axis = np.array([0.0, 0.0, 1.0])
        else:
            axis = axis / axis_norm

        omega_mag = req.spin_fraction_critical * omega_crit
        omega_vec = (axis * omega_mag).tolist()
        period_hours = (2.0 * math.pi / omega_mag / 3600.0) if omega_mag > 1e-12 else None

        # Classify planet archetype label
        if req.water_mass_fraction >= 0.05:
            planet_class = "Water-Rich / Differentiated"
        elif req.iron_core_fraction >= 0.55:
            planet_class = "Iron-Rich / Super-Mercury Class"
        elif req.mass_earth >= 2.0:
            planet_class = "Super-Earth / Differentiated Rocky"
        elif req.mass_earth <= 0.15:
            planet_class = "Planetary Embryo / Differentiated"
        else:
            planet_class = "Rocky / Differentiated"

        if req.mass_earth > 12.0:
            warnings.append(
                f"Mass {req.mass_earth:.2f} M_earth exceeds the headline rocky-planet range (0.01–12 M_earth)."
            )

        profile = BodyProfile(
            name=req.name,
            planet_class=planet_class,
            total_mass=Quantity(
                value=req.mass_earth,
                unit="M_earth",
                derivation="user_requested_mass",
            ),
            radius=Quantity(
                value=radius_m,
                unit="m",
                derivation=f"structure_model:{radial_profile.solver}",
            ),
            mean_density=Quantity(
                value=rho,
                unit="kg/m^3",
                derivation="M / (4/3 pi R^3)",
            ),
            surface_gravity=Quantity(
                value=grav,
                unit="m/s^2",
                derivation="G M / R^2",
            ),
            escape_velocity=Quantity(
                value=v_esc,
                unit="m/s",
                derivation="sqrt(2 G M / R)",
            ),
            moment_of_inertia_factor=round(i_mr2, 4),
            layers=layers,
            iron_core_fraction=req.iron_core_fraction,
            silicate_mantle_fraction=req.silicate_mantle_fraction,
            water_mass_fraction=req.water_mass_fraction,
            atmosphere_mass_fraction=req.atmosphere_mass_fraction,
            rotation_period_hours=round(period_hours, 3) if period_hours else None,
            spin_fraction_critical=req.spin_fraction_critical,
            rotation_vector_rad_s=omega_vec,
            surface_temperature_k=req.surface_temperature_k,
            radial_profile=radial_profile,
            generator={
                "solver": radial_profile.solver,
                "core_eos": req.core_eos,
                "mantle_eos": req.mantle_eos,
                "water_eos": req.water_eos,
            },
            warnings=warnings,
        )
        self._profiles[profile.profile_id] = profile
        return profile

    def get_profile(self, profile_id: UUID) -> BodyProfile | None:
        """Retrieve a previously instantiated `BodyProfile` by UUID.

        Args:
            profile_id: Unique profile UUID.

        Returns:
            Matching `BodyProfile`, or `None` if not found in the current session store.
        """
        return self._profiles.get(profile_id)

    def list_profiles(self) -> list[BodyProfile]:
        """Return all planet profiles instantiated during the current backend session.

        Returns:
            List of `BodyProfile` objects.
        """
        return list(self._profiles.values())


profile_service = ProfileService()
