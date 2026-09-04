from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class FamilyLabel(str, Enum):
    SD2 = "SD2"
    FLUX = "FLUX"
    FIREFLY = "Firefly"


@dataclass(frozen=True)
class PipelineThresholds:
    detection_probability: float
    localization_iou: float
    localization_pixel_f1: float
    attribution_confidence: float

    @classmethod
    def defaults(cls) -> "PipelineThresholds":
        return cls(
            detection_probability=0.80,
            localization_iou=0.60,
            localization_pixel_f1=0.75,
            attribution_confidence=0.70,
        )


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class CaseManifestRecord:
    case_id: str
    source_coco_id: str
    split: str
    image_path: str
    ground_truth_mask_path: str
    family_label: FamilyLabel
    generator_subtype: str
    mask_type: str
    generation_variant: str
    image_width: int
    image_height: int
    ground_truth_area_ratio: float
    image_sha256: str
    mask_sha256: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CaseManifestRecord":
        required = [
            "case_id",
            "source_coco_id",
            "split",
            "image_path",
            "ground_truth_mask_path",
            "family_label",
            "generator_subtype",
            "mask_type",
            "generation_variant",
            "image_width",
            "image_height",
            "ground_truth_area_ratio",
            "image_sha256",
            "mask_sha256",
        ]
        missing = [field_name for field_name in required if field_name not in payload]
        if missing:
            raise ValueError(f"case manifest missing fields: {', '.join(missing)}")
        family = FamilyLabel(str(payload["family_label"]))
        return cls(
            case_id=str(payload["case_id"]),
            source_coco_id=str(payload["source_coco_id"]),
            split=str(payload["split"]),
            image_path=str(payload["image_path"]),
            ground_truth_mask_path=str(payload["ground_truth_mask_path"]),
            family_label=family,
            generator_subtype=str(payload["generator_subtype"]),
            mask_type=str(payload["mask_type"]),
            generation_variant=str(payload["generation_variant"]),
            image_width=int(payload["image_width"]),
            image_height=int(payload["image_height"]),
            ground_truth_area_ratio=float(payload["ground_truth_area_ratio"]),
            image_sha256=str(payload["image_sha256"]),
            mask_sha256=str(payload["mask_sha256"]),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["family_label"] = self.family_label.value
        return data


@dataclass(frozen=True)
class DetectionResult:
    tampered_probability: float
    is_tampered: bool
    threshold: float
    explanation_heatmap_path: str
    latency_ms: int
    model_version: str


@dataclass(frozen=True)
class LocalizationResult:
    probability_mask_path: str
    binary_mask_path: str
    overlay_path: str
    bounding_boxes: list[BoundingBox]
    predicted_area_ratio: float
    postprocess_version: str
    latency_ms: int
    model_version: str
    pixel_iou: float | None = None
    pixel_f1: float | None = None


@dataclass(frozen=True)
class AttributionResult:
    predicted_family: FamilyLabel
    confidence: float
    class_probabilities: dict[FamilyLabel, float]
    crop_bbox: BoundingBox
    context_crop_path: str
    masked_crop_path: str
    latency_ms: int
    model_version: str


@dataclass(frozen=True)
class PipelineResult:
    case_id: str
    status: str
    detection: DetectionResult
    localization: LocalizationResult | None
    attribution: AttributionResult | None
    total_latency_ms: int
    pipeline_version: str
    cache_key: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return _json_ready(asdict(self))


def build_cache_key(case: CaseManifestRecord, model_versions: list[str], pipeline_version: str) -> str:
    payload = {
        "case_id": case.case_id,
        "image_sha256": case.image_sha256,
        "mask_sha256": case.mask_sha256,
        "model_versions": model_versions,
        "pipeline_version": pipeline_version,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _json_ready(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {(_json_ready(key)): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value

