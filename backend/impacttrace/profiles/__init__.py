"""Component 2: Planet Profile and Composition System."""

from impacttrace.profiles.eos_registry import EOS_REGISTRY, EOSSpec, get_eos, list_eos
from impacttrace.profiles.service import ProfileService, profile_service
from impacttrace.profiles.templates import PLANET_TEMPLATES, get_template, list_templates
from impacttrace.profiles.woma_adapter import (
    generate_analytic_layered_profile,
    generate_woma_hydrostatic_profile,
    place_particles_seagen,
)

__all__ = [
    "EOS_REGISTRY",
    "EOSSpec",
    "PLANET_TEMPLATES",
    "ProfileService",
    "generate_analytic_layered_profile",
    "generate_woma_hydrostatic_profile",
    "get_eos",
    "get_template",
    "list_eos",
    "list_templates",
    "place_particles_seagen",
    "profile_service",
]
