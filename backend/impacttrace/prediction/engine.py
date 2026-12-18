"""Component 4: Unified Collision Prediction Engine."""

from __future__ import annotations

from impacttrace.logging_config import get_logger, log_event, timed_stage
from impacttrace.prediction.collresolve_adapter import predict_ls2012
from impacttrace.prediction.compatibility import (
    evaluate_compatibility,
    select_best_compatible_model,
)
from impacttrace.prediction.dou_adapter import get_dou_suite
from impacttrace.prediction.registry import DATASET_REGISTRY, MODEL_REGISTRY
from impacttrace.prediction.shard_adapter import shard_interpolator
from impacttrace.prediction.winter_resnet_adapter import winter_resnet_predictor
from impacttrace.schemas.collision import CollisionConfiguration
from impacttrace.schemas.common import ApplicabilityStatus, ErrorCode, ImpactTraceError
from impacttrace.schemas.prediction import (
    CompatibilityReport,
    DatasetCard,
    ModelCard,
    RawModelPrediction,
)


logger = get_logger("prediction.engine")


class CollisionPredictionEngine:
    """Orchestrates compatibility checking, automatic model selection, and CPU inference."""

    def list_models(self) -> list[ModelCard]:
        """Return model cards for all registered ML, catalogue, and analytic collision predictors.

        Returns:
            List of `ModelCard` schemas.
        """
        return list(MODEL_REGISTRY.values())

    def list_datasets(self) -> list[DatasetCard]:
        """Return dataset cards documenting provenance, EOS, and domain ranges for all bundled datasets.

        Returns:
            List of `DatasetCard` schemas.
        """
        return list(DATASET_REGISTRY.values())

    def check_all_compatibility(
        self, config: CollisionConfiguration
    ) -> list[CompatibilityReport]:
        """Evaluate compatibility of a collision configuration against every registered prediction model.

        Args:
            config: Canonical `CollisionConfiguration`.

        Returns:
            List of `CompatibilityReport` objects sorted by applicability.
        """
        return [
            evaluate_compatibility(config, card) for card in MODEL_REGISTRY.values()
        ]

    def predict(
        self,
        config: CollisionConfiguration,
        preferred_model_id: str | None = None,
    ) -> RawModelPrediction:
        """Select a scientifically compatible model (or validate a preferred model) and run collision prediction.

        Args:
            config: Canonical `CollisionConfiguration`.
            preferred_model_id: Optional explicit model ID; auto-selected when `None`.

        Returns:
            `RawModelPrediction` containing predicted remnant properties and compatibility warnings.

        Raises:
            ImpactTraceError: If the requested model is unknown, unavailable, or scientifically incompatible.
        """
        with timed_stage(
            logger,
            "ml_collision_prediction",
            preferred_model=preferred_model_id or "auto",
            M_tar=round(config.kinematics.target_mass_earth, 4),
            gamma=round(config.kinematics.mass_ratio_gamma, 4),
            b=round(config.kinematics.impact_parameter_b, 4),
            v_mutual=round(config.kinematics.normalized_impact_velocity, 3),
        ) as out:
            try:
                card, report, _all_reports = select_best_compatible_model(
                    config, preferred_model_id=preferred_model_id
                )
            except ValueError as exc:
                raise ImpactTraceError(
                    ErrorCode.INVALID_INPUT,
                    str(exc),
                    field_paths=["preferred_model_id"],
                ) from exc

            log_event(
                logger,
                20,
                f"Compatibility decision: model={card.model_id} status={report.status.value}",
                model_id=card.model_id,
                applicability=report.status.value,
                mapped_features=report.mapped_features,
                warnings=report.warnings,
            )

            if report.status == ApplicabilityStatus.UNSUPPORTED:
                raise ImpactTraceError(
                    ErrorCode.MODEL_INPUT_UNSUPPORTED,
                    f"Collision configuration is unsupported by '{card.model_id}': "
                    + "; ".join(report.rejection_reasons),
                    context={
                        "model_id": card.model_id,
                        "rejection_reasons": report.rejection_reasons,
                        "recommended_alternatives": report.recommended_alternatives,
                        "compatibility_report": report.model_dump(),
                    },
                    http_status=422,
                )

            if card.model_id.startswith("dou_dataset"):
                suite = get_dou_suite(card.model_id)
                pred = suite.predict(report.mapped_features, report)
            elif card.model_id == "shard_catalogue_v1":
                pred = shard_interpolator.predict(report.mapped_features, report)
            elif card.model_id == "collresolve_ls2012_v1":
                pred = predict_ls2012(config, report)
            elif card.model_id == "winter_resnet_v1":
                pred = winter_resnet_predictor.predict(config, report)
            else:
                raise ImpactTraceError(
                    ErrorCode.MODEL_ARTIFACT_INVALID,
                    f"No inference backend wired for model '{card.model_id}'.",
                )

            out.update(
                {
                    "selected_model": pred.model_id,
                    "regime": pred.collision_regime,
                    "M_lr_earth": pred.largest_remnant_mass_earth,
                    "M_slr_earth": pred.second_remnant_mass_earth,
                }
            )
            return pred


prediction_engine = CollisionPredictionEngine()
