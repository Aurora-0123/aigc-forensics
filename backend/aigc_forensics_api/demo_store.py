from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


ASSET_FIELDS = {
    "image": ("image_path", "image.png"),
    "gt_mask": ("ground_truth_mask_path", "gt_mask.png"),
    "pipeline_result": ("pipeline_result_path", "pipeline_result.json"),
    "stage1_heatmap": ("stage1_heatmap_path", "stage1_nfa_heatmap.png"),
    "stage2_binary_mask": ("stage2_binary_mask_path", "stage2_mesorch_binary_mask.png"),
    "stage2_probability_mask": ("stage2_probability_mask_path", "stage2_mesorch_probability_mask.png"),
    "stage2_overlay": ("stage2_overlay_path", "stage2_mesorch_overlay.png"),
}


class DemoDatasetStore:
    def __init__(self, dataset_root: str | Path):
        self.dataset_root = Path(dataset_root)
        manifest_path = self.dataset_root / "manifest.jsonl"
        if not manifest_path.exists():
            raise FileNotFoundError(f"demo dataset manifest not found: {manifest_path}")
        self._cases = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self._cases_by_id = {str(case["case_id"]): case for case in self._cases}
        self._thresholds = self._read_thresholds()

    def list_cases(
        self,
        family: str | None = None,
        sample_type: str | None = None,
        generator_subtype: str | None = None,
        mask_type: str | None = None,
        query: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        items = list(self._cases)
        if family:
            items = [case for case in items if case["family_label"] == family]
        if sample_type:
            items = [case for case in items if str(case.get("sample_type", "positive")) == sample_type]
        if generator_subtype:
            items = [case for case in items if case["generator_subtype"] == generator_subtype]
        if mask_type:
            items = [case for case in items if case["mask_type"] == mask_type]
        if query:
            needle = query.lower()
            items = [
                case
                for case in items
                if needle in str(case["case_id"]).lower() or needle in str(case["source_coco_id"]).lower()
            ]
        items.sort(key=lambda case: (int(case.get("rank", 0)), str(case["case_id"])))
        total = len(items)
        start = max(page - 1, 0) * page_size
        return {
            "items": [self._case_summary(case) for case in items[start : start + page_size]],
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        case = self._cases_by_id.get(case_id)
        if case is None:
            return None
        result = self._read_pipeline_result(case_id)
        payload = dict(self._case_summary(case))
        payload["assets"] = {
            name: f"/api/assets/{case_id}/{name}"
            for name in ASSET_FIELDS
            if name != "pipeline_result" and self.resolve_asset_path(case_id, name).exists()
        }
        payload["pipeline_result"] = result
        payload["model_versions"] = _model_versions(result)
        return payload

    def stats(self) -> dict[str, Any]:
        positive_cases = [case for case in self._cases if str(case.get("sample_type", "positive")) == "positive"]
        return {
            "total": len(self._cases),
            "families": dict(sorted(Counter(case["family_label"] for case in self._cases).items())),
            "generator_subtypes": dict(sorted(Counter(case["generator_subtype"] for case in self._cases).items())),
            "mask_types": dict(sorted(Counter(case["mask_type"] for case in self._cases).items())),
            "sample_types": dict(sorted(Counter(str(case.get("sample_type", "positive")) for case in self._cases).items())),
            "thresholds": self._thresholds,
            "score": _metric_summary(positive_cases, "score"),
            "detection_probability": _metric_summary(positive_cases, "detection_probability"),
            "localization_iou": _metric_summary(positive_cases, "localization_iou"),
            "localization_pixel_f1": _metric_summary(positive_cases, "localization_pixel_f1"),
            "attribution_confidence": _metric_summary(positive_cases, "attribution_confidence"),
        }

    def resolve_asset_path(self, case_id: str, asset_name: str) -> Path:
        case = self._cases_by_id.get(case_id)
        if case is None:
            raise KeyError(case_id)
        if asset_name not in ASSET_FIELDS:
            raise KeyError(asset_name)
        field_name, file_name = ASSET_FIELDS[asset_name]
        return self._resolve_path(case, field_name, file_name)

    def _case_summary(self, case: dict[str, Any]) -> dict[str, Any]:
        return {
            "rank": int(case["rank"]),
            "case_id": str(case["case_id"]),
            "source_coco_id": str(case["source_coco_id"]),
            "family_label": str(case["family_label"]),
            "generator_subtype": str(case["generator_subtype"]),
            "mask_type": str(case["mask_type"]),
            "sample_type": str(case.get("sample_type", "positive")),
            "label": int(case.get("label", 1)),
            "score": float(case.get("score", 0.0)),
            "detection_probability": float(case.get("detection_probability", 0.0)),
            "localization_iou": float(case.get("localization_iou", 0.0)),
            "localization_pixel_f1": float(case.get("localization_pixel_f1", 0.0)),
            "attribution_confidence": float(case.get("attribution_confidence", 0.0)),
        }

    def _read_pipeline_result(self, case_id: str) -> dict[str, Any]:
        path = self.resolve_asset_path(case_id, "pipeline_result")
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _resolve_path(self, case: dict[str, Any], field_name: str, file_name: str) -> Path:
        candidates = []
        value = case.get(field_name)
        if value:
            candidates.append(Path(str(value)))
        case_dir = Path(str(case.get("case_dir", "")))
        if case_dir:
            candidates.append(case_dir / file_name)
        case_dirs = sorted((self.dataset_root / "cases").glob(f"*_{case['case_id']}"))
        candidates.extend(case_dir / file_name for case_dir in case_dirs)
        candidates.append(self.dataset_root / "cases" / str(case["case_id"]) / file_name)

        for candidate in candidates:
            if candidate.is_absolute() and candidate.exists():
                return candidate
            if candidate.exists():
                return candidate
            rooted = self.dataset_root / candidate
            if rooted.exists():
                return rooted
        return candidates[0]

    def _read_thresholds(self) -> dict[str, Any]:
        selection_path = self.dataset_root / "selection.json"
        if not selection_path.exists():
            return {}
        payload = json.loads(selection_path.read_text(encoding="utf-8"))
        return dict(payload.get("thresholds") or {})


def _metric_summary(cases: list[dict[str, Any]], field_name: str) -> dict[str, float]:
    values = sorted(float(case[field_name]) for case in cases if field_name in case)
    if not values:
        return {"min": 0.0, "avg": 0.0, "max": 0.0}
    return {"min": values[0], "avg": sum(values) / len(values), "max": values[-1]}


def _model_versions(result: dict[str, Any]) -> dict[str, str]:
    return {
        "detection": str((result.get("detection") or {}).get("model_version", "")),
        "localization": str((result.get("localization") or {}).get("model_version", "")),
        "attribution": str((result.get("attribution") or {}).get("model_version", "")),
    }
