from __future__ import annotations

from dataclasses import dataclass

from aigc_forensics.adapters.base import AttributionAdapter, DetectionAdapter, LocalizationAdapter
from aigc_forensics.contracts import (
    CaseManifestRecord,
    PipelineResult,
    PipelineThresholds,
    build_cache_key,
)


@dataclass
class PipelineRunner:
    detector: DetectionAdapter
    localizer: LocalizationAdapter
    attributor: AttributionAdapter
    pipeline_version: str = "pipeline-v1"
    thresholds: PipelineThresholds | None = None

    def run(self, case: CaseManifestRecord) -> PipelineResult:
        thresholds = self.thresholds or PipelineThresholds.defaults()
        detection = self.detector.detect(case, thresholds)
        if not detection.is_tampered:
            return PipelineResult(
                case_id=case.case_id,
                status="not_tampered",
                detection=detection,
                localization=None,
                attribution=None,
                total_latency_ms=detection.latency_ms,
                pipeline_version=self.pipeline_version,
                cache_key=build_cache_key(case, [detection.model_version], self.pipeline_version),
            )

        localization = self.localizer.localize(case, thresholds)
        attribution = self.attributor.attribute(
            case=case,
            predicted_mask_path=localization.binary_mask_path,
            localization=localization,
            thresholds=thresholds,
        )
        model_versions = [
            detection.model_version,
            localization.model_version,
            localization.postprocess_version,
            attribution.model_version,
        ]
        return PipelineResult(
            case_id=case.case_id,
            status="attributed",
            detection=detection,
            localization=localization,
            attribution=attribution,
            total_latency_ms=detection.latency_ms + localization.latency_ms + attribution.latency_ms,
            pipeline_version=self.pipeline_version,
            cache_key=build_cache_key(case, model_versions, self.pipeline_version),
        )

