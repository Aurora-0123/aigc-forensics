from __future__ import annotations

import argparse
import csv
from pathlib import Path

from aigc_forensics.contracts import FamilyLabel, PipelineThresholds
from aigc_forensics.screening import (
    ScreeningRecord,
    load_screening_records_from_pipeline_results,
    select_success_cases,
    select_top_success_cases,
    write_selected_cases_json,
)


def _record_from_row(row: dict[str, str]) -> ScreeningRecord:
    return ScreeningRecord(
        case_id=row["case_id"],
        source_coco_id=row["source_coco_id"],
        family_label=FamilyLabel(row["family_label"]),
        generator_subtype=row["generator_subtype"],
        mask_type=row["mask_type"],
        detection_probability=float(row["detection_probability"]),
        localization_iou=float(row["localization_iou"]),
        localization_pixel_f1=float(row["localization_pixel_f1"]),
        predicted_family=FamilyLabel(row["predicted_family"]),
        attribution_confidence=float(row["attribution_confidence"]),
        total_latency_ms=int(float(row["total_latency_ms"])),
        result_path=row.get("result_path", ""),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument(
        "--mode",
        choices=["top", "deterministic"],
        default="top",
        help="top ranks by quality score; deterministic keeps the older source-diverse deterministic selection.",
    )
    args = parser.parse_args()

    if args.input_csv:
        with args.input_csv.open(newline="", encoding="utf-8") as handle:
            records = [_record_from_row(row) for row in csv.DictReader(handle)]
    else:
        if not args.results_dir or not args.manifest:
            raise SystemExit("--results-dir and --manifest are required when --input-csv is not provided")
        records = load_screening_records_from_pipeline_results(args.results_dir, args.manifest)

    thresholds = PipelineThresholds.defaults()
    if args.mode == "top":
        selected = select_top_success_cases(records, thresholds, args.limit)
    else:
        selected = select_success_cases(records, thresholds, args.limit)
    write_selected_cases_json(selected, thresholds, args.output_json, args.results_dir or Path(""))
    print(f"selected {len(selected)} cases")
    print(f"output {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
