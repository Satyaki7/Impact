"""Service layer for Impact Atlas (35-Case Curated Scientific Catalogue).

Loads and validates the versioned JSON catalogue once at startup, provides fast
faceted filtering/search, returns complete case dossiers, and gates Sandbox launch
payloads strictly on validated `SimulationRecipe` availability.
"""

from __future__ import annotations

import json
from pathlib import Path

from impacttrace.schemas.atlas import (
    AtlasCaseRecord,
    AtlasCaseSummary,
    AtlasFacets,
    AtlasLaunchConfigResponse,
    AtlasListResponse,
)

CATALOGUE_JSON_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "origins" / "impact_atlas_v1.json"
)


class ImpactAtlasService:
    """Read-only curated scientific catalogue service for Impact Atlas."""

    def __init__(self, json_path: Path = CATALOGUE_JSON_PATH) -> None:
        """Load and validate the versioned Impact Atlas JSON catalogue on initialization.

        Args:
            json_path: Path to `impact_atlas_v1.json`.
        """
        self.json_path = json_path
        self._catalogue_version: str = "1.0.0"
        self._cases: list[AtlasCaseRecord] = []
        self._by_id: dict[str, AtlasCaseRecord] = {}
        self._load()

    def _load(self) -> None:
        """Load.
        """
        raw = json.loads(self.json_path.read_text(encoding="utf-8"))
        self._catalogue_version = str(raw.get("catalogue_version", "1.0.0"))
        parsed: list[AtlasCaseRecord] = []
        for entry in raw.get("cases", []):
            rec = AtlasCaseRecord.model_validate(entry)
            parsed.append(rec)
        self._cases = parsed
        self._by_id = {c.identification.case_id.upper(): c for c in parsed}

    @property
    def total_cases(self) -> int:
        """Return the total number of curated cases loaded in Impact Atlas."""
        return len(self._cases)

    def _to_summary(self, rec: AtlasCaseRecord) -> AtlasCaseSummary:
        """Project a full `AtlasCaseRecord` into a compact `AtlasCaseSummary` for list and card views.

        Args:
            rec: Validated `AtlasCaseRecord`.

        Returns:
            Compact `AtlasCaseSummary` including Sandbox matchup fields when launchable.
        """
        recipe = rec.impacttrace_simulation.recipe
        return AtlasCaseSummary(
            case_id=rec.identification.case_id,
            record_version=rec.record_version,
            slug=rec.identification.slug,
            title=rec.identification.title,
            short_title=rec.identification.short_title,
            body=rec.identification.body,
            object_type=rec.identification.object_type,
            planetary_system=rec.identification.planetary_system,
            domain_category=rec.identification.domain_category,
            domain_slug=rec.identification.domain_slug,
            short_summary=rec.published_science.short_summary,
            concise_story=rec.published_science.concise_story,
            era_label=rec.published_science.era_label,
            what_we_see_today=rec.published_science.what_we_see_today,
            target_name=recipe.target_name if recipe else None,
            impactor_name=recipe.impactor_name if recipe else None,
            target_mass_earth=recipe.target_mass_earth if recipe else None,
            impactor_mass_earth=recipe.impactor_mass_earth if recipe else None,
            speed_v_esc=recipe.speed_v_esc if recipe else None,
            impact_angle_deg=recipe.impact_angle_deg if recipe else None,
            evidence_category=rec.assessment.evidence_category,
            evidence_category_label=rec.assessment.evidence_category_label,
            docx_feasibility_level=rec.assessment.docx_feasibility_level,
            disposition=rec.impacttrace_simulation.disposition,
            disposition_label=rec.impacttrace_simulation.disposition_label,
            can_launch_in_sandbox=rec.impacttrace_simulation.can_launch_in_sandbox,
            has_unverified_2026_claims=rec.published_science.has_unverified_2026_claims,
            citation_count=len(rec.published_science.citations),
        )

    def _build_facets(self) -> AtlasFacets:
        """Aggregate available domains, evidence categories, feasibility levels, and dispositions for filtering.

        Returns:
            `AtlasFacets` schema.
        """
        seen_domains: dict[str, str] = {}
        for c in self._cases:
            seen_domains.setdefault(c.identification.domain_slug, c.identification.domain_category)
        return AtlasFacets(
            domains=[{"slug": k, "label": v} for k, v in seen_domains.items()],
            evidence_categories=["A", "B", "C", "D", "E"],
            feasibility_levels=["L1", "L2", "L3", "L4"],
            dispositions=["approximate_reconstruction", "illustrative", "display_only"],
        )

    def list_cases(
        self,
        *,
        domain: str | None = None,
        evidence_category: str | None = None,
        feasibility_level: str | None = None,
        disposition: str | None = None,
        launchable_only: bool = False,
        search: str | None = None,
    ) -> AtlasListResponse:
        """Filter and search Impact Atlas cases by domain, evidence, feasibility, disposition, launchability, or text.

        Args:
            domain: Optional domain slug or label.
            evidence_category: Optional category letter (`A`–`E`).
            feasibility_level: Optional catalogue level (`L1`–`L4`).
            disposition: Optional ImpactTrace disposition.
            launchable_only: If True, return only Sandbox-ready interactive case studies.
            search: Optional free-text query matched against title, body, system, and citations.

        Returns:
            `AtlasListResponse` with facet metadata and matching summaries.
        """
        filtered = self._cases
        if domain:
            d_norm = domain.strip().lower()
            filtered = [
                c
                for c in filtered
                if c.identification.domain_slug == d_norm
                or c.identification.domain_category.lower() == d_norm
            ]
        if evidence_category:
            ec = evidence_category.strip().upper()
            filtered = [c for c in filtered if c.assessment.evidence_category == ec]
        if feasibility_level:
            fl = feasibility_level.strip().upper()
            filtered = [c for c in filtered if c.assessment.docx_feasibility_level == fl]
        if disposition:
            dp = disposition.strip().lower()
            filtered = [c for c in filtered if c.impacttrace_simulation.disposition == dp]
        if launchable_only:
            filtered = [c for c in filtered if c.impacttrace_simulation.can_launch_in_sandbox]
        if search and search.strip():
            q = search.strip().lower()
            def _matches(c: AtlasCaseRecord) -> bool:
                """Return True if the normalized search query matches a case's ID, title, body, system, or citations.

                Args:
                    c: Candidate `AtlasCaseRecord`.
                """
                haystack = " ".join(
                    [
                        c.identification.case_id,
                        c.identification.title,
                        c.identification.short_title,
                        c.identification.body,
                        c.identification.planetary_system,
                        c.identification.domain_category,
                        c.identification.hypothesis_name,
                        c.published_science.short_summary,
                        " ".join(cit.raw_citation for cit in c.published_science.citations),
                    ]
                ).lower()
                return q in haystack

            filtered = [c for c in filtered if _matches(c)]

        return AtlasListResponse(
            catalogue_version=self._catalogue_version,
            total_cases=len(self._cases),
            filtered_count=len(filtered),
            facets=self._build_facets(),
            cases=[self._to_summary(c) for c in filtered],
        )

    def get_case(self, case_id: str) -> AtlasCaseRecord | None:
        """Retrieve the full `AtlasCaseRecord` dossier for a case ID (case-insensitive).

        Args:
            case_id: Case identifier such as `CASE-07`.

        Returns:
            Matching `AtlasCaseRecord`, or `None` if unknown.
        """
        return self._by_id.get(case_id.strip().upper())

    def get_launch_config(self, case_id: str) -> AtlasLaunchConfigResponse:
        """Return the validated Sandbox launch recipe for an eligible Impact Atlas case.

        Args:
            case_id: Case identifier such as `CASE-07`.

        Returns:
            `AtlasLaunchConfigResponse` containing planets, velocity, angle, and fidelity.

        Raises:
            KeyError: If `case_id` does not exist.
            ValueError: If the case is not eligible to launch in the Sandbox.
        """
        rec = self.get_case(case_id)
        if rec is None:
            raise KeyError(f"Unknown Impact Atlas case '{case_id}'.")
        sim = rec.impacttrace_simulation
        if not sim.can_launch_in_sandbox or sim.recipe is None:
            missing = "; ".join(sim.missing_capabilities) if sim.missing_capabilities else sim.limitation_summary
            raise ValueError(
                f"Case {rec.identification.case_id} ({rec.identification.short_title}) cannot be "
                f"launched in Sandbox (disposition: {sim.disposition_label}). "
                f"Missing capabilities / reason: {missing}"
            )
        return AtlasLaunchConfigResponse(
            case_id=rec.identification.case_id,
            record_version=rec.record_version,
            case_title=rec.identification.title,
            disposition=sim.disposition,
            recipe=sim.recipe,
        )


impact_atlas_service = ImpactAtlasService()
