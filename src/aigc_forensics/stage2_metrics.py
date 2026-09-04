from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean, median
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Stage2LocalizationRecord:
    case_id: str
    family_label: str
    generator_subtype: str
    mask_type: str
    pixel_iou: float | None
    pixel_f1: float | None
    predicted_area_ratio: float | None
    ground_truth_area_ratio: float | None
    latency_ms: int | None
    model_version: str = ""
    postprocess_version: str = ""
    binary_mask_path: str = ""
    probability_mask_path: str = ""
    overlay_path: str = ""
    result_path: str = ""

    def area_abs_error(self) -> float | None:
        if self.predicted_area_ratio is None or self.ground_truth_area_ratio is None:
            return None
        return abs(self.predicted_area_ratio - self.ground_truth_area_ratio)


def compute_stage2_summary(
    records: Sequence[Stage2LocalizationRecord],
    iou_threshold: float,
    f1_threshold: float,
) -> dict[str, object]:
    valid_iou = _values(record.pixel_iou for record in records)
    valid_f1 = _values(record.pixel_f1 for record in records)
    valid_pairs = [record for record in records if record.pixel_iou is not None and record.pixel_f1 is not None]
    area_errors = _values(record.area_abs_error() for record in records)
    latencies = [float(record.latency_ms) for record in records if record.latency_ms is not None]

    return {
        "sample_count": len(records),
        "valid_localization_count": len(valid_pairs),
        "iou_threshold": iou_threshold,
        "pixel_f1_threshold": f1_threshold,
        "mean_iou": _mean_or_none(valid_iou),
        "median_iou": _median_or_none(valid_iou),
        "mean_pixel_f1": _mean_or_none(valid_f1),
        "median_pixel_f1": _median_or_none(valid_f1),
        "iou_pass_rate": _pass_rate(valid_iou, iou_threshold),
        "pixel_f1_pass_rate": _pass_rate(valid_f1, f1_threshold),
        "both_thresholds_pass_rate": _both_pass_rate(valid_pairs, iou_threshold, f1_threshold),
        "mean_area_ratio_abs_error": _mean_or_none(area_errors),
        "median_area_ratio_abs_error": _median_or_none(area_errors),
        "mean_latency_ms": _mean_or_none(latencies),
        "median_latency_ms": _median_or_none(latencies),
        "unavailable_metrics": _unavailable(valid_iou, valid_f1, area_errors, latencies),
    }


def threshold_curve(
    records: Sequence[Stage2LocalizationRecord],
    thresholds: Iterable[float] | None = None,
) -> list[dict[str, float]]:
    cutoffs = list(thresholds) if thresholds is not None else [idx / 100 for idx in range(101)]
    ious = _values(record.pixel_iou for record in records)
    f1s = _values(record.pixel_f1 for record in records)
    rows = []
    for threshold in cutoffs:
        rows.append(
            {
                "threshold": float(threshold),
                "iou_pass_rate": _pass_rate(ious, threshold),
                "pixel_f1_pass_rate": _pass_rate(f1s, threshold),
            }
        )
    return rows


def metric_distribution(records: Sequence[Stage2LocalizationRecord]) -> list[dict[str, object]]:
    rows = []
    groups: dict[tuple[str, str], list[float]] = {}
    for record in records:
        if record.pixel_iou is not None:
            groups.setdefault((record.family_label, "pixel_iou"), []).append(record.pixel_iou)
        if record.pixel_f1 is not None:
            groups.setdefault((record.family_label, "pixel_f1"), []).append(record.pixel_f1)
        error = record.area_abs_error()
        if error is not None:
            groups.setdefault((record.family_label, "area_abs_error"), []).append(error)

    for (family, metric), values in sorted(groups.items()):
        sorted_values = sorted(values)
        rows.append(
            {
                "family_label": family,
                "metric": metric,
                "count": len(sorted_values),
                "mean": mean(sorted_values),
                "std": _std(sorted_values),
                "min": sorted_values[0],
                "p25": _percentile(sorted_values, 0.25),
                "median": median(sorted_values),
                "p75": _percentile(sorted_values, 0.75),
                "max": sorted_values[-1],
            }
        )
    return rows


def summarize_by_family(
    records: Sequence[Stage2LocalizationRecord],
    iou_threshold: float,
    f1_threshold: float,
) -> list[dict[str, object]]:
    rows = []
    for family in sorted({record.family_label for record in records}):
        summary = compute_stage2_summary(
            [record for record in records if record.family_label == family],
            iou_threshold=iou_threshold,
            f1_threshold=f1_threshold,
        )
        rows.append({"family_label": family, **summary})
    return rows


def _values(values: Iterable[float | None]) -> list[float]:
    return [float(value) for value in values if value is not None and math.isfinite(float(value))]


def _mean_or_none(values: Sequence[float]) -> float | None:
    return _clean_float(mean(values)) if values else None


def _median_or_none(values: Sequence[float]) -> float | None:
    return _clean_float(median(values)) if values else None


def _pass_rate(values: Sequence[float], threshold: float) -> float | None:
    if not values:
        return None
    return _clean_float(sum(1 for value in values if value >= threshold) / len(values))


def _both_pass_rate(records: Sequence[Stage2LocalizationRecord], iou_threshold: float, f1_threshold: float) -> float | None:
    if not records:
        return None
    return _clean_float(
        sum(1 for record in records if record.pixel_iou >= iou_threshold and record.pixel_f1 >= f1_threshold) / len(records)
    )


def _unavailable(
    ious: Sequence[float],
    f1s: Sequence[float],
    area_errors: Sequence[float],
    latencies: Sequence[float],
) -> list[str]:
    unavailable = []
    if not ious:
        unavailable.extend(["mean_iou", "median_iou", "iou_pass_rate"])
    if not f1s:
        unavailable.extend(["mean_pixel_f1", "median_pixel_f1", "pixel_f1_pass_rate"])
    if not area_errors:
        unavailable.extend(["mean_area_ratio_abs_error", "median_area_ratio_abs_error"])
    if not latencies:
        unavailable.extend(["mean_latency_ms", "median_latency_ms"])
    return unavailable


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    return _clean_float(math.sqrt(sum((value - avg) ** 2 for value in values) / len(values)))


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    position = (len(values) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    weight = position - lower
    return _clean_float(values[lower] * (1 - weight) + values[upper] * weight)


def _clean_float(value: float) -> float:
    value = float(value)
    rounded = round(value, 12)
    return rounded if abs(rounded - value) < 1e-15 else value
