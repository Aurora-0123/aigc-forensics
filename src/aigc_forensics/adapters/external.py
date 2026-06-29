from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from string import Template

from aigc_forensics.adapters.base import AttributionAdapter, DetectionAdapter, LocalizationAdapter
from aigc_forensics.contracts import (
    AttributionResult,
    BoundingBox,
    CaseManifestRecord,
    DetectionResult,
    FamilyLabel,
    LocalizationResult,
    PipelineThresholds,
)


@dataclass(frozen=True)
class CommandTemplate:
    argv: list[str]

    def render(self, variables: dict[str, str]) -> list[str]:
        return [Template(part).safe_substitute(variables) for part in self.argv]


def _run_json_command(command: list[str]) -> dict:
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    return json.loads(completed.stdout)


class ExternalDetectionAdapter(DetectionAdapter):
    def __init__(self, command: CommandTemplate, model_version: str):
        self.command = command
        self.model_version = model_version

    def detect(self, case: CaseManifestRecord, thresholds: PipelineThresholds) -> DetectionResult:
        payload = _run_json_command(
            self.command.render(
                {
                    "image_path": case.image_path,
                    "threshold": str(thresholds.detection_probability),
                }
            )
        )
        probability = float(payload["tampered_probability"])
        return DetectionResult(
            tampered_probability=probability,
            is_tampered=probability >= thresholds.detection_probability,
            threshold=thresholds.detection_probability,
            explanation_heatmap_path=str(payload.get("explanation_heatmap_path", "")),
            latency_ms=int(payload.get("latency_ms", 0)),
            model_version=self.model_version,
        )


class ExternalLocalizationAdapter(LocalizationAdapter):
    def __init__(self, command: CommandTemplate, model_version: str, postprocess_version: str):
        self.command = command
        self.model_version = model_version
        self.postprocess_version = postprocess_version

    def localize(self, case: CaseManifestRecord, thresholds: PipelineThresholds) -> LocalizationResult:
        payload = _run_json_command(
            self.command.render(
                {
                    "image_path": case.image_path,
                    "ground_truth_mask_path": case.ground_truth_mask_path,
                }
            )
        )
        boxes = [BoundingBox(**box) for box in payload.get("bounding_boxes", [])]
        return LocalizationResult(
            probability_mask_path=str(payload["probability_mask_path"]),
            binary_mask_path=str(payload["binary_mask_path"]),
            overlay_path=str(payload["overlay_path"]),
            bounding_boxes=boxes,
            predicted_area_ratio=float(payload["predicted_area_ratio"]),
            postprocess_version=self.postprocess_version,
            latency_ms=int(payload.get("latency_ms", 0)),
            model_version=self.model_version,
            pixel_iou=payload.get("pixel_iou"),
            pixel_f1=payload.get("pixel_f1"),
        )


class ExternalAttributionAdapter(AttributionAdapter):
    def __init__(self, command: CommandTemplate, model_version: str):
        self.command = command
        self.model_version = model_version

    def attribute(
        self,
        case: CaseManifestRecord,
        predicted_mask_path: str,
        localization: LocalizationResult,
        thresholds: PipelineThresholds,
    ) -> AttributionResult:
        payload = _run_json_command(
            self.command.render(
                {
                    "image_path": case.image_path,
                    "predicted_mask_path": predicted_mask_path,
                }
            )
        )
        bbox = payload.get("crop_bbox") or {"x": 0, "y": 0, "width": 0, "height": 0}
        return AttributionResult(
            predicted_family=FamilyLabel(str(payload["predicted_family"])),
            confidence=float(payload["confidence"]),
            class_probabilities={
                FamilyLabel(str(label)): float(probability)
                for label, probability in payload["class_probabilities"].items()
            },
            crop_bbox=BoundingBox(**bbox),
            context_crop_path=str(payload.get("context_crop_path", "")),
            masked_crop_path=str(payload.get("masked_crop_path", "")),
            latency_ms=int(payload.get("latency_ms", 0)),
            model_version=self.model_version,
        )

