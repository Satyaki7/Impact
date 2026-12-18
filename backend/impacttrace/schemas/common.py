"""Common cross-cutting types: units, provenance, method labels, error envelope."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


SCHEMA_VERSION = "1.0.0"


class MethodLabel(str, Enum):
    ANALYTIC = "analytic"
    STRUCTURE_MODEL = "structure_model"
    ML = "ml"
    CATALOGUE = "catalogue"
    SPH_POSTPROCESSED = "sph_postprocessed"
    DERIVED_POSTPROCESSING = "derived_postprocessing"
    SCHEMATIC = "schematic"
    OBSERVATION = "observation"
    PUBLISHED_HYPOTHESIS = "published_hypothesis"


class ApplicabilityStatus(str, Enum):
    SUPPORTED = "supported"
    LIMITED = "limited"
    UNSUPPORTED = "unsupported"


class ErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    UNIT_ERROR = "UNIT_ERROR"
    PROFILE_NOT_CONVERGED = "PROFILE_NOT_CONVERGED"
    MODEL_INPUT_UNSUPPORTED = "MODEL_INPUT_UNSUPPORTED"
    OUT_OF_DOMAIN = "OUT_OF_DOMAIN"
    MODEL_ARTIFACT_INVALID = "MODEL_ARTIFACT_INVALID"
    JOB_RESOURCE_DENIED = "JOB_RESOURCE_DENIED"
    SIMULATOR_UNAVAILABLE = "SIMULATOR_UNAVAILABLE"
    SIMULATION_FAILED = "SIMULATION_FAILED"
    POSTPROCESSING_INDETERMINATE = "POSTPROCESSING_INDETERMINATE"
    ARTIFACT_MISSING = "ARTIFACT_MISSING"
    SCHEMA_VERSION_UNSUPPORTED = "SCHEMA_VERSION_UNSUPPORTED"


class Quantity(BaseModel):
    """A physical quantity with an explicit declared unit."""

    value: float
    unit: str
    uncertainty: float | None = None
    derivation: str | None = None


class ArtifactRef(BaseModel):
    artifact_id: UUID = Field(default_factory=uuid4)
    uri: str
    media_type: str
    size_bytes: int
    sha256: str
    schema_version: str | None = SCHEMA_VERSION
    description: str | None = None


class ErrorEnvelope(BaseModel):
    error_code: ErrorCode
    message: str
    field_paths: list[str] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ImpactTraceError(Exception):
    """Domain exception carrying a structured ErrorEnvelope."""

    def __init__(
        self,
        error_code: ErrorCode,
        message: str,
        field_paths: list[str] | None = None,
        context: dict[str, Any] | None = None,
        http_status: int = 400,
    ) -> None:
        """Construct a structured domain exception that serializes to an API `ErrorEnvelope`.

        Args:
            code: Machine-readable `ErrorCode` enum member.
            message: Human-readable explanation of the failure.
            field_paths: Optional list of offending request field paths.
            details: Optional dictionary of structured diagnostic context.
            http_status: HTTP status code returned by FastAPI (default 400).
        """
        super().__init__(message)
        self.http_status = http_status
        self.envelope = ErrorEnvelope(
            error_code=error_code,
            message=message,
            field_paths=field_paths or [],
            context=context or {},
        )
