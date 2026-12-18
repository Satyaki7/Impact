"""Impact Atlas curated planetary collision case endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from impacttrace.atlas.service import impact_atlas_service
from impacttrace.schemas.common import ErrorCode, ImpactTraceError

router = APIRouter(tags=["atlas"])


@router.get("/origins-library/cases")
def list_impact_atlas_cases(
    domain: str | None = None,
    evidence_category: str | None = None,
    feasibility_level: str | None = None,
    disposition: str | None = None,
    launchable_only: bool = False,
    search: str | None = None,
):
    """GET `/api/v1/origins-library/cases`: list and filter curated Impact Atlas planetary collision cases."""
    return impact_atlas_service.list_cases(
        domain=domain,
        evidence_category=evidence_category,
        feasibility_level=feasibility_level,
        disposition=disposition,
        launchable_only=launchable_only,
        search=search,
    )


@router.get("/origins-library/cases/{case_id}")
def get_impact_atlas_case(case_id: str):
    """GET `/api/v1/origins-library/cases/{case_id}`: fetch the full dossier for a single Impact Atlas case."""
    rec = impact_atlas_service.get_case(case_id)
    if rec is None:
        raise ImpactTraceError(
            ErrorCode.ARTIFACT_MISSING,
            f"Impact Atlas case '{case_id}' not found.",
            http_status=404,
        )
    return rec


@router.get("/origins-library/cases/{case_id}/launch-config")
def get_impact_atlas_launch_config(case_id: str):
    """GET `/api/v1/origins-library/cases/{case_id}/launch-config`: fetch the Sandbox launch recipe for an eligible case (HTTP 422 if non-launchable)."""
    try:
        return impact_atlas_service.get_launch_config(case_id)
    except KeyError as exc:
        raise ImpactTraceError(ErrorCode.ARTIFACT_MISSING, str(exc), http_status=404) from exc
    except ValueError as exc:
        raise ImpactTraceError(ErrorCode.INVALID_INPUT, str(exc), http_status=422) from exc
