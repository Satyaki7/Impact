"""Versioned Pydantic schemas for the Impact Atlas (35-Case Scientific Catalogue).

Strictly separates:
1. `published_science` — immutable curated literature dossier, independent evidence
   dimensions (Category A-E, Observational Confidence, Numerical Support,
   Scientific Consensus, Remaining Uncertainty), competing hypotheses, and citations
   with explicit `verification_status` (flagging 2026 source claims).
2. `impacttrace_simulation` — ImpactTrace-specific capability disposition
   (`display_only`, `illustrative`, `approximate_reconstruction`), explicit missing
   capabilities, and optional gated `SimulationRecipe` for eligible cases only.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


EvidenceCategory = Literal["A", "B", "C", "D", "E"]
DocxFeasibilityLevel = Literal["L1", "L2", "L3", "L4"]
ImpactTraceDisposition = Literal[
    "display_only",
    "illustrative",
    "approximate_reconstruction",
]
VerificationStatus = Literal[
    "verified_literature",
    "unverified_source_claim",
    "pending_editorial_review",
]


class CaseIdentification(BaseModel):
    case_id: str = Field(..., pattern=r"^CASE-\d{2}$")
    slug: str
    title: str
    short_title: str
    body: str
    object_type: str
    planetary_system: str
    hypothesis_name: str
    domain_category: str
    domain_slug: str


class EvidenceAssessment(BaseModel):
    """Independent, uncollapsed multi-axis scientific evidence assessment."""

    evidence_category: EvidenceCategory
    evidence_category_label: str
    observational_confidence: str
    numerical_modeling_support: str
    scientific_consensus: str
    remaining_uncertainty: str
    docx_feasibility_level: DocxFeasibilityLevel
    docx_feasibility_note: str = (
        "Catalogue authors' literature feasibility rating (L1-L4), independent of "
        "current ImpactTrace solver support."
    )


class EvidenceItem(BaseModel):
    kind: Literal[
        "observation",
        "published_model_assumption",
        "inferred_collision_parameter",
        "published_simulation_result",
        "source_document_claim",
    ]
    statement: str
    verification_status: VerificationStatus = "pending_editorial_review"
    provenance_note: str | None = None


class CitationRecord(BaseModel):
    raw_citation: str
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    source_type: Literal["journal", "preprint", "mission_archive", "catalog_reference"] = (
        "catalog_reference"
    )
    verification_status: VerificationStatus = "pending_editorial_review"


class PublishedScience(BaseModel):
    """Curated scientific reference dossier — never overwritten by simulation runs."""

    short_summary: str
    concise_story: str = ""
    era_label: str = ""
    what_we_see_today: str = ""
    proposed_collision_history: str
    scientific_explanation_and_competing_hypotheses: str
    observational_evidence_and_simulation_research: str
    original_simulation_method: str
    original_data_or_code_public: str
    parameters_requiring_estimation: str
    measured_observables: list[EvidenceItem] = Field(default_factory=list)
    model_assumptions_and_inferred: list[EvidenceItem] = Field(default_factory=list)
    competing_hypotheses: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    citations: list[CitationRecord] = Field(default_factory=list)
    has_unverified_2026_claims: bool = False
    editorial_verification_note: str | None = None


class RecipeParameterProvenance(BaseModel):
    parameter: str
    value: float | str
    unit: str
    source_kind: Literal["published_benchmark", "user_confirmed_assumption", "model_scaling"]
    source_citation: str
    notes: str = ""


class SimulationRecipe(BaseModel):
    """Explicit, provenance-tagged Sandbox launch configuration for eligible cases."""

    recipe_version: str = "1.0.0"
    reconstruction_status: Literal[
        "parameterized_with_assumptions",
        "published_parameter_set",
    ] = "parameterized_with_assumptions"
    supported_methods: list[Literal["sph", "ml_prediction"]] = Field(default_factory=list)
    recommended_method: Literal["sph", "ml_prediction"] = "sph"
    experiment_title: str
    target_name: str = "Target Planet"
    impactor_name: str = "Impactor Planet"
    target_template_id: str | None = None
    impactor_template_id: str | None = None
    target_mass_earth: float = Field(..., gt=0.0, le=20.0)
    impactor_mass_earth: float = Field(..., gt=0.0, le=20.0)
    target_iron_fraction: float = Field(default=0.30, ge=0.0, le=1.0)
    impactor_iron_fraction: float = Field(default=0.30, ge=0.0, le=1.0)
    target_water_fraction: float = Field(default=0.0, ge=0.0, le=0.6)
    impactor_water_fraction: float = Field(default=0.0, ge=0.0, le=0.6)
    speed_v_esc: float = Field(..., gt=0.0, le=30.0)
    impact_angle_deg: float = Field(..., ge=0.0, le=90.0)
    default_fidelity: Literal["high", "higher", "research"] = "high"
    explicit_assumptions: list[str] = Field(default_factory=list)
    parameter_provenance: list[RecipeParameterProvenance] = Field(default_factory=list)
    known_model_limitations: list[str] = Field(default_factory=list)
    reconstruction_disclaimer: str = (
        "ImpactTrace-generated approximate reconstruction. Results reflect this solver's "
        "EOS, particle resolution, and explicit assumptions — not a verified faithful "
        "reproduction of the published paper."
    )


class AtlasCapabilityAssessment(BaseModel):
    """Independent assessment of what the current ImpactTrace engine can and cannot do."""

    disposition: ImpactTraceDisposition
    disposition_label: str
    can_launch_in_sandbox: bool = False
    limitation_summary: str
    what_impacttrace_can_demonstrate: str
    what_impacttrace_cannot_demonstrate: str
    missing_capabilities: list[str] = Field(default_factory=list)
    additional_software_or_data_needed: str = ""
    recipe: SimulationRecipe | None = None


class AtlasCaseRecord(BaseModel):
    schema_version: str = "1.0.0"
    record_version: str = "1.0.0"
    identification: CaseIdentification
    assessment: EvidenceAssessment
    published_science: PublishedScience
    impacttrace_simulation: AtlasCapabilityAssessment


class AtlasCaseSummary(BaseModel):
    """Compact record for fast list/filter responses."""

    case_id: str
    record_version: str
    slug: str
    title: str
    short_title: str
    body: str
    object_type: str
    planetary_system: str
    domain_category: str
    domain_slug: str
    short_summary: str
    concise_story: str = ""
    era_label: str = ""
    what_we_see_today: str = ""
    target_name: str | None = None
    impactor_name: str | None = None
    target_mass_earth: float | None = None
    impactor_mass_earth: float | None = None
    speed_v_esc: float | None = None
    impact_angle_deg: float | None = None
    evidence_category: EvidenceCategory
    evidence_category_label: str
    docx_feasibility_level: DocxFeasibilityLevel
    disposition: ImpactTraceDisposition
    disposition_label: str
    can_launch_in_sandbox: bool
    has_unverified_2026_claims: bool
    citation_count: int


class AtlasFacets(BaseModel):
    domains: list[dict[str, str]]
    evidence_categories: list[str]
    feasibility_levels: list[str]
    dispositions: list[str]


class AtlasListResponse(BaseModel):
    catalogue_name: str = "Impact Atlas"
    subtitle: str = "Documented planetary collision cases"
    catalogue_version: str = "1.0.0"
    total_cases: int
    filtered_count: int
    facets: AtlasFacets
    cases: list[AtlasCaseSummary]


class AtlasLaunchConfigResponse(BaseModel):
    case_id: str
    record_version: str
    case_title: str
    disposition: ImpactTraceDisposition
    recipe: SimulationRecipe
