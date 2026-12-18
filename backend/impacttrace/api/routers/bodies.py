"""Planet templates and custom differentiated body profile endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter

from impacttrace.profiles.service import profile_service
from impacttrace.schemas.common import ErrorCode, ImpactTraceError
from impacttrace.schemas.planet import ProfileCreateRequest
from impacttrace.visualization.engine import build_planet_visualization

router = APIRouter(tags=["bodies"])


@router.get("/templates")
def get_templates():
    """Get templates."""
    return profile_service.list_templates()


@router.post("/templates/{template_id}/instantiate")
def instantiate_template(template_id: str, use_woma_solver: bool = True):
    """POST `/api/v1/templates/{template_id}/instantiate`: build a hydrostatic `BodyProfile` and 3D cutaway payload from a template."""
    profile = profile_service.create_from_template(template_id, use_woma_solver=use_woma_solver)
    viz = build_planet_visualization(profile)
    return {"profile": profile, "visualization": viz}


@router.post("/profiles")
def create_profile(req: ProfileCreateRequest):
    """POST `/api/v1/profiles`: construct a custom differentiated planet profile and its 3D interior visualization payload."""
    profile = profile_service.create_profile(req)
    viz = build_planet_visualization(profile)
    return {"profile": profile, "visualization": viz}


@router.get("/profiles")
def list_profiles():
    """List profiles."""
    return profile_service.list_profiles()


@router.get("/profiles/{profile_id}")
def get_profile(profile_id: UUID):
    """GET `/api/v1/profiles/{profile_id}`: fetch a previously created planet profile and its 3D visualization payload."""
    prof = profile_service.get_profile(profile_id)
    if prof is None:
        raise ImpactTraceError(ErrorCode.ARTIFACT_MISSING, f"Profile {profile_id} not found.", http_status=404)
    return {"profile": prof, "visualization": build_planet_visualization(prof)}
