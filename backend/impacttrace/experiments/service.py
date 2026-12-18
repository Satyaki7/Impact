"""Component 10: Experiment Management Service (save, retrieve, compare, branch)."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from impacttrace.collision.engine import build_collision_configuration
from impacttrace.experiments.database import ExperimentRow, create_db_session_factory
from impacttrace.normalization.normalizer import normalize_prediction_result
from impacttrace.prediction.engine import prediction_engine
from impacttrace.profiles.service import profile_service
from impacttrace.schemas.collision import CollisionConfiguration
from impacttrace.schemas.common import ErrorCode, ImpactTraceError
from impacttrace.schemas.experiment import (
    ExperimentComparisonResponse,
    ExperimentCreateRequest,
    ExperimentRecord,
)
from impacttrace.schemas.result import NormalizedImpactResult


class ExperimentService:
    """Manages reproducible, versioned experiments in SQLite/PostgreSQL."""

    def __init__(self, db_url: str | None = None) -> None:
        """Initialize the ExperimentService backed by SQLite/PostgreSQL.

        Args:
            db_url: Optional database URL override.
        """
        self._session_factory = create_db_session_factory(db_url)

    def create_and_run_experiment(self, req: ExperimentCreateRequest) -> ExperimentRecord:
        """Build a collision configuration, execute ML prediction, normalize outcomes, and persist the experiment.

        Args:
            req: `ExperimentCreateRequest` with title, tags, and collision input.

        Returns:
            Persisted `ExperimentRecord` with immutable `config_hash`.
        """
        ci = req.collision_input
        target = ci.target_profile or (
            profile_service.get_profile(ci.target_profile_id) if ci.target_profile_id else None
        )
        impactor = ci.impactor_profile or (
            profile_service.get_profile(ci.impactor_profile_id) if ci.impactor_profile_id else None
        )
        if target is None or impactor is None:
            raise ImpactTraceError(
                ErrorCode.INVALID_INPUT,
                "Both target and impactor profiles must be provided (by ID or inline BodyProfile).",
                field_paths=["collision_input.target_profile", "collision_input.impactor_profile"],
            )

        config = build_collision_configuration(ci, target=target, impactor=impactor)
        raw_pred = prediction_engine.predict(config, preferred_model_id=ci.preferred_model_id)
        norm_result = normalize_prediction_result(config, raw_pred)

        record = ExperimentRecord(
            title=req.title,
            description=req.description,
            tags=req.tags,
            parent_experiment_id=req.parent_experiment_id,
            config_hash=config.config_hash,
            configuration=config,
            result=norm_result,
            notes=req.notes,
        )
        self._save_record(record)
        return record

    def save_record(self, record: ExperimentRecord) -> ExperimentRecord:
        """Persist a pre-built `ExperimentRecord` (such as a saved SPH simulation) into the database.

        Args:
            record: `ExperimentRecord` to save.

        Returns:
            The saved `ExperimentRecord`.
        """
        self._save_record(record)
        return record

    def _save_record(self, record: ExperimentRecord) -> None:
        """Serialize and insert an `ExperimentRecord` row into SQLAlchemy storage.

        Args:
            record: `ExperimentRecord` instance to commit.
        """
        with self._session_factory() as session:
            row = ExperimentRow(
                experiment_id=str(record.experiment_id),
                workspace_id=record.workspace_id,
                owner_id=record.owner_id,
                title=record.title,
                description=record.description,
                tags_json=json.dumps(record.tags),
                parent_experiment_id=(
                    str(record.parent_experiment_id) if record.parent_experiment_id else None
                ),
                config_hash=record.config_hash,
                configuration_json=record.configuration.model_dump_json(),
                result_json=record.result.model_dump_json() if record.result else None,
                notes=record.notes,
                created_at=record.created_at,
            )
            session.add(row)
            session.commit()

    def _row_to_record(self, row: ExperimentRow) -> ExperimentRecord:
        """Deserialize an `ExperimentRow` ORM object back into a typed `ExperimentRecord`.

        Args:
            row: SQLAlchemy `ExperimentRow`.

        Returns:
            Reconstructed `ExperimentRecord`.
        """
        return ExperimentRecord(
            experiment_id=UUID(row.experiment_id),
            workspace_id=row.workspace_id,
            owner_id=row.owner_id,
            title=row.title,
            description=row.description,
            tags=json.loads(row.tags_json),
            parent_experiment_id=(
                UUID(row.parent_experiment_id) if row.parent_experiment_id else None
            ),
            config_hash=row.config_hash,
            configuration=CollisionConfiguration.model_validate_json(row.configuration_json),
            result=(
                NormalizedImpactResult.model_validate_json(row.result_json)
                if row.result_json
                else None
            ),
            notes=row.notes,
            created_at=row.created_at,
        )

    def get_experiment(self, experiment_id: UUID) -> ExperimentRecord | None:
        """Fetch a single persisted `ExperimentRecord` by UUID.

        Args:
            experiment_id: Experiment UUID.

        Returns:
            Matching `ExperimentRecord`, or `None` if not found.
        """
        with self._session_factory() as session:
            row = session.get(ExperimentRow, str(experiment_id))
            return self._row_to_record(row) if row else None

    def list_experiments(self, limit: int = 50) -> list[ExperimentRecord]:
        """Return the most recent persisted experiment records ordered newest-first.

        Args:
            limit: Maximum number of rows to return (default 50).

        Returns:
            List of `ExperimentRecord` objects.
        """
        with self._session_factory() as session:
            rows = (
                session.query(ExperimentRow)
                .order_by(ExperimentRow.created_at.desc())
                .limit(limit)
                .all()
            )
            return [self._row_to_record(r) for r in rows]

    def compare_experiments(self, experiment_ids: list[UUID]) -> ExperimentComparisonResponse:
        """Align key physical parameters and remnant outcomes across two or more saved experiments.

        Args:
            experiment_ids: List of experiment UUIDs to compare.

        Returns:
            `ExperimentComparisonResponse` highlighting method differences and aligned metrics.

        Raises:
            ImpactTraceError: If any requested experiment UUID is missing.
        """
        records: list[ExperimentRecord] = []
        for eid in experiment_ids:
            rec = self.get_experiment(eid)
            if rec is None:
                raise ImpactTraceError(
                    ErrorCode.ARTIFACT_MISSING,
                    f"Experiment '{eid}' not found.",
                    http_status=404,
                )
            records.append(rec)

        aligned: list[dict[str, Any]] = []
        methods_seen: set[str] = set()
        models_seen: set[str] = set()

        for rec in records:
            res = rec.result
            kin = rec.configuration.kinematics
            lr = res.remnants[0] if (res and len(res.remnants) > 0) else None
            slr = res.remnants[1] if (res and len(res.remnants) > 1) else None
            if res:
                methods_seen.add(res.method.value)
                models_seen.add(str(res.provenance.get("model_id", "unknown")))
            aligned.append(
                {
                    "experiment_id": str(rec.experiment_id),
                    "title": rec.title,
                    "method": res.method.value if res else "none",
                    "model_id": res.provenance.get("model_id") if res else None,
                    "target_mass_earth": round(kin.target_mass_earth, 4),
                    "gamma": round(kin.mass_ratio_gamma, 4),
                    "b": round(kin.impact_parameter_b, 4),
                    "v_mutual": round(kin.normalized_impact_velocity, 4),
                    "collision_regime": res.collision_regime if res else None,
                    "lr_mass_earth": lr.mass.value if lr else 0.0,
                    "lr_iron_fraction": lr.iron_mass_fraction if lr else None,
                    "slr_mass_earth": slr.mass.value if slr else 0.0,
                    "debris_mass_earth": res.debris.total_mass.value if (res and res.debris) else None,
                }
            )

        method_diffs: list[str] = []
        if len(methods_seen) > 1:
            method_diffs.append(
                f"Compared experiments use different scientific methods ({', '.join(sorted(methods_seen))}); "
                "ML predictions, catalogue interpolations, and SPH runs have distinct epistemic status."
            )
        if len(models_seen) > 1:
            method_diffs.append(
                f"Compared experiments use different models/datasets ({', '.join(sorted(models_seen))})."
            )

        limitations = [
            "Scalar ML models do not provide verified energy or angular-momentum conservation.",
            "Compare remnant iron fractions only across models that explicitly track core composition.",
        ]

        return ExperimentComparisonResponse(
            experiments=records,
            aligned_metrics=aligned,
            method_differences=method_diffs,
            limitations=limitations,
        )


experiment_service = ExperimentService()
