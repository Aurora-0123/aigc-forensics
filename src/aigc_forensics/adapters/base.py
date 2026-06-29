from __future__ import annotations

from typing import Protocol

from aigc_forensics.contracts import (
    AttributionResult,
    CaseManifestRecord,
    DetectionResult,
    LocalizationResult,
    PipelineThresholds,
)


class DetectionAdapter(Protocol):
    def detect(self, case: CaseManifestRecord, thresholds: PipelineThresholds) -> DetectionResult:
        """Run stage-one image-level tampering detection."""


class LocalizationAdapter(Protocol):
    def localize(self, case: CaseManifestRecord, thresholds: PipelineThresholds) -> LocalizationResult:
        """Run stage-two pixel-level localization and fixed post-processing."""


class AttributionAdapter(Protocol):
    def attribute(
        self,
        case: CaseManifestRecord,
        predicted_mask_path: str,
        localization: LocalizationResult,
        thresholds: PipelineThresholds,
    ) -> AttributionResult:
        """Run stage-three attribution using only the predicted mask."""

