from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from aigc_forensics.contracts import CaseManifestRecord, FamilyLabel, PipelineThresholds


@dataclass(frozen=True)
class ScreeningRecord:
    case_id: str
    source_coco_id: str
    family_label: FamilyLabel
    generator_subtype: str
    mask_type: str
    detection_probability: float
    localization_iou: float
    localization_pixel_f1: float
    predicted_family: FamilyLabel
    attribution_confidence: float
    total_latency_ms: int
    result_path: str = ""

    def passes(self, thresholds: PipelineThresholds) -> bool:
        return (
            self.detection_probability >= thresholds.detection_probability
            and self.localization_iou >= thresholds.localization_iou
            and self.localization_pixel_f1 >= thresholds.localization_pixel_f1
            and self.predicted_family == self.family_label
            and self.attribution_confidence >= thresholds.attribution_confidence
        )

    def normalized_margin(self, thresholds: PipelineThresholds) -> float:
        margins = [
            self.detection_probability - thresholds.detection_probability,
            self.localization_iou - thresholds.localization_iou,
            self.localization_pixel_f1 - thresholds.localization_pixel_f1,
            self.attribution_confidence - thresholds.attribution_confidence,
        ]
        return min(margins)

    def score(self, thresholds: PipelineThresholds) -> float:
        return (
            self.normalized_margin(thresholds) * 10.0
            + self.detection_probability
            + self.localization_iou
            + self.localization_pixel_f1
            + self.attribution_confidence
        )


def select_success_cases(
    records: Iterable[ScreeningRecord],
    thresholds: PipelineThresholds,
    limit: int = 500,
) -> list[ScreeningRecord]:
    passing = [record for record in records if record.passes(thresholds)]
    passing.sort(
        key=lambda record: (
            -record.normalized_margin(thresholds),
            record.total_latency_ms,
            record.case_id,
        )
    )
    selected: list[ScreeningRecord] = []
    used_source_ids: set[str] = set()
    for record in passing:
        if len(selected) >= limit:
            break
        if record.source_coco_id in used_source_ids:
            continue
        selected.append(record)
        used_source_ids.add(record.source_coco_id)
    if len(selected) < limit:
        selected_ids = {record.case_id for record in selected}
        for record in passing:
            if len(selected) >= limit:
                break
            if record.case_id not in selected_ids:
                selected.append(record)
                selected_ids.add(record.case_id)
    selected.sort(key=lambda record: record.case_id)
    return selected


def select_top_success_cases(
    records: Iterable[ScreeningRecord],
    thresholds: PipelineThresholds,
    limit: int = 300,
) -> list[ScreeningRecord]:
    passing = [record for record in records if record.passes(thresholds)]
    passing.sort(
        key=lambda record: (
            -record.score(thresholds),
            record.total_latency_ms,
            record.case_id,
        )
    )
    return passing[:limit]


def load_screening_records_from_pipeline_results(
    results_dir: Path,
    manifest_path: Path,
) -> list[ScreeningRecord]:
    cases = _load_manifest_cases(manifest_path)
    records: list[ScreeningRecord] = []
    for result_path in sorted(results_dir.rglob("pipeline_result.json")):
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        case_id = str(payload["case_id"])
        case = cases.get(case_id)
        if case is None:
            continue
        detection = payload.get("detection") or {}
        localization = payload.get("localization") or {}
        attribution = payload.get("attribution") or {}
        if not detection or not localization or not attribution:
            continue
        records.append(
            ScreeningRecord(
                case_id=case.case_id,
                source_coco_id=case.source_coco_id,
                family_label=case.family_label,
                generator_subtype=case.generator_subtype,
                mask_type=case.mask_type,
                detection_probability=float(detection.get("tampered_probability", 0.0)),
                localization_iou=float(localization.get("pixel_iou") or 0.0),
                localization_pixel_f1=float(localization.get("pixel_f1") or 0.0),
                predicted_family=FamilyLabel(str(attribution.get("predicted_family"))),
                attribution_confidence=float(attribution.get("confidence", 0.0)),
                total_latency_ms=int(payload.get("total_latency_ms", 0)),
                result_path=str(result_path),
            )
        )
    return records


def write_selected_cases_json(
    records: list[ScreeningRecord],
    thresholds: PipelineThresholds,
    output_path: Path,
    results_dir: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected_cases = []
    for rank, record in enumerate(records, start=1):
        selected_cases.append(
            {
                "rank": rank,
                "case_id": record.case_id,
                "source_coco_id": record.source_coco_id,
                "family_label": record.family_label.value,
                "generator_subtype": record.generator_subtype,
                "mask_type": record.mask_type,
                "detection_probability": record.detection_probability,
                "localization_iou": record.localization_iou,
                "localization_pixel_f1": record.localization_pixel_f1,
                "predicted_family": record.predicted_family.value,
                "attribution_confidence": record.attribution_confidence,
                "total_latency_ms": record.total_latency_ms,
                "score": record.score(thresholds),
                "result_path": record.result_path or (results_dir / record.case_id / "pipeline_result.json").as_posix(),
            }
        )
    payload = {
        "count": len(selected_cases),
        "thresholds": {
            "detection_probability": thresholds.detection_probability,
            "localization_iou": thresholds.localization_iou,
            "localization_pixel_f1": thresholds.localization_pixel_f1,
            "attribution_confidence": thresholds.attribution_confidence,
        },
        "selected_cases": selected_cases,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_manifest_cases(manifest_path: Path) -> dict[str, CaseManifestRecord]:
    cases = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = CaseManifestRecord.from_dict(json.loads(line))
        cases[case.case_id] = case
    return cases
