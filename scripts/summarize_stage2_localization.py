from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from aigc_forensics.stage2_metrics import (
    Stage2LocalizationRecord,
    compute_stage2_summary,
    metric_distribution,
    summarize_by_family,
    threshold_curve,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize Stage-2 Mesorch localization results into chart-ready files.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/stage2_measurement_demo600"))
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--f1-threshold", type=float, default=0.75)
    args = parser.parse_args()

    records = _load_records(args.results_dir, args.manifest)
    if not records:
        raise SystemExit(f"no pipeline_result.json files with localization found under {args.results_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = compute_stage2_summary(records, args.iou_threshold, args.f1_threshold)
    summary["results_dir"] = str(args.results_dir)
    summary["manifest_files"] = [str(path) for path in args.manifest]

    _write_json(args.output_dir / "stage2_metrics_summary.json", summary)
    _write_case_scores(args.output_dir / "stage2_case_scores.csv", records, args.iou_threshold, args.f1_threshold)
    _write_threshold_curve(args.output_dir / "stage2_threshold_curve.csv", threshold_curve(records))
    _write_distribution(args.output_dir / "stage2_distribution_by_family.csv", metric_distribution(records))
    _write_by_family(args.output_dir / "stage2_metrics_by_family.csv", summarize_by_family(records, args.iou_threshold, args.f1_threshold))
    _write_area_errors(args.output_dir / "stage2_area_ratio_errors.csv", records)
    _write_readme(args.output_dir / "README_stage2_measurement.txt", summary)

    print(f"records={len(records)}")
    print(f"summary={args.output_dir / 'stage2_metrics_summary.json'}")
    print(f"case_scores={args.output_dir / 'stage2_case_scores.csv'}")
    return 0


def _load_records(results_dir: Path, manifests: list[Path]) -> list[Stage2LocalizationRecord]:
    manifest_lookup = _load_manifest_lookup(manifests)
    records = []
    for path in sorted(results_dir.rglob("pipeline_result.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        localization = payload.get("localization") or {}
        if not localization:
            continue
        case_id = str(payload.get("case_id") or path.parent.name)
        metadata = manifest_lookup.get(case_id, {})
        records.append(
            Stage2LocalizationRecord(
                case_id=case_id,
                family_label=str(metadata.get("family_label") or payload.get("family_label") or "unknown"),
                generator_subtype=str(metadata.get("generator_subtype") or payload.get("generator_subtype") or ""),
                mask_type=str(metadata.get("mask_type") or payload.get("mask_type") or ""),
                pixel_iou=_float_or_none(localization.get("pixel_iou")),
                pixel_f1=_float_or_none(localization.get("pixel_f1")),
                predicted_area_ratio=_float_or_none(localization.get("predicted_area_ratio")),
                ground_truth_area_ratio=_float_or_none(metadata.get("ground_truth_area_ratio")),
                latency_ms=_int_or_none(localization.get("latency_ms")),
                model_version=str(localization.get("model_version") or ""),
                postprocess_version=str(localization.get("postprocess_version") or ""),
                binary_mask_path=str(localization.get("binary_mask_path") or ""),
                probability_mask_path=str(localization.get("probability_mask_path") or ""),
                overlay_path=str(localization.get("overlay_path") or ""),
                result_path=str(path),
            )
        )
    return records


def _load_manifest_lookup(paths: list[Path]) -> dict[str, dict[str, Any]]:
    lookup = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            case_id = str(payload.get("case_id") or Path(str(payload.get("image_path", ""))).stem)
            lookup[case_id] = {
                "family_label": str(payload.get("family_label") or "unknown"),
                "generator_subtype": str(payload.get("generator_subtype") or ""),
                "mask_type": str(payload.get("mask_type") or ""),
                "ground_truth_area_ratio": _float_or_none(payload.get("ground_truth_area_ratio")),
            }
    return lookup


def _write_case_scores(
    path: Path,
    records: list[Stage2LocalizationRecord],
    iou_threshold: float,
    f1_threshold: float,
) -> None:
    fields = [
        "case_id",
        "family_label",
        "generator_subtype",
        "mask_type",
        "pixel_iou",
        "pixel_f1",
        "iou_pass",
        "pixel_f1_pass",
        "both_pass",
        "predicted_area_ratio",
        "ground_truth_area_ratio",
        "area_ratio_abs_error",
        "latency_ms",
        "model_version",
        "postprocess_version",
        "binary_mask_path",
        "probability_mask_path",
        "overlay_path",
        "result_path",
    ]
    rows = []
    for record in records:
        iou_pass = _pass_bool(record.pixel_iou, iou_threshold)
        f1_pass = _pass_bool(record.pixel_f1, f1_threshold)
        rows.append(
            {
                "case_id": record.case_id,
                "family_label": record.family_label,
                "generator_subtype": record.generator_subtype,
                "mask_type": record.mask_type,
                "pixel_iou": record.pixel_iou,
                "pixel_f1": record.pixel_f1,
                "iou_pass": iou_pass,
                "pixel_f1_pass": f1_pass,
                "both_pass": iou_pass and f1_pass if iou_pass is not None and f1_pass is not None else None,
                "predicted_area_ratio": record.predicted_area_ratio,
                "ground_truth_area_ratio": record.ground_truth_area_ratio,
                "area_ratio_abs_error": record.area_abs_error(),
                "latency_ms": record.latency_ms,
                "model_version": record.model_version,
                "postprocess_version": record.postprocess_version,
                "binary_mask_path": record.binary_mask_path,
                "probability_mask_path": record.probability_mask_path,
                "overlay_path": record.overlay_path,
                "result_path": record.result_path,
            }
        )
    _write_rows(path, rows, fields)


def _write_threshold_curve(path: Path, rows: list[dict[str, object]]) -> None:
    _write_rows(path, rows, ["threshold", "iou_pass_rate", "pixel_f1_pass_rate"])


def _write_distribution(path: Path, rows: list[dict[str, object]]) -> None:
    _write_rows(path, rows, ["family_label", "metric", "count", "mean", "std", "min", "p25", "median", "p75", "max"])


def _write_by_family(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "family_label",
        "sample_count",
        "valid_localization_count",
        "iou_threshold",
        "pixel_f1_threshold",
        "mean_iou",
        "median_iou",
        "mean_pixel_f1",
        "median_pixel_f1",
        "iou_pass_rate",
        "pixel_f1_pass_rate",
        "both_thresholds_pass_rate",
        "mean_area_ratio_abs_error",
        "median_area_ratio_abs_error",
        "mean_latency_ms",
        "median_latency_ms",
    ]
    _write_rows(path, rows, fields)


def _write_area_errors(path: Path, records: list[Stage2LocalizationRecord]) -> None:
    rows = [
        {
            "case_id": record.case_id,
            "family_label": record.family_label,
            "predicted_area_ratio": record.predicted_area_ratio,
            "ground_truth_area_ratio": record.ground_truth_area_ratio,
            "area_ratio_abs_error": record.area_abs_error(),
        }
        for record in records
    ]
    _write_rows(path, rows, ["case_id", "family_label", "predicted_area_ratio", "ground_truth_area_ratio", "area_ratio_abs_error"])


def _write_rows(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_readme(path: Path, summary: dict[str, object]) -> None:
    lines = [
        "Stage 2 Mesorch localization measurement outputs",
        "",
        "Download this directory or the zip created by scripts/package_stage2_results.py for figure generation.",
        "Core files:",
        "- stage2_metrics_summary.json",
        "- stage2_case_scores.csv",
        "- stage2_metrics_by_family.csv",
        "- stage2_threshold_curve.csv",
        "- stage2_distribution_by_family.csv",
        "- stage2_area_ratio_errors.csv",
        "",
        f"sample_count: {summary.get('sample_count')}",
        f"valid_localization_count: {summary.get('valid_localization_count')}",
        f"mean_iou: {summary.get('mean_iou')}",
        f"mean_pixel_f1: {summary.get('mean_pixel_f1')}",
    ]
    unavailable = summary.get("unavailable_metrics") or []
    if unavailable:
        lines.extend(["", "Unavailable metrics:", ", ".join(str(item) for item in unavailable)])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _float_or_none(value: object) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _int_or_none(value: object) -> int | None:
    if value is None or value == "":
        return None
    return int(float(value))


def _pass_bool(value: float | None, threshold: float) -> bool | None:
    if value is None:
        return None
    return value >= threshold


if __name__ == "__main__":
    raise SystemExit(main())
