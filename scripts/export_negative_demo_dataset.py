from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


def export_negative_demo_dataset(
    manifest_path: Path,
    stage1_results_dir: Path,
    output_dir: Path,
    limit: int | None = None,
) -> dict[str, int]:
    records = _read_jsonl(manifest_path)
    if limit is not None:
        records = records[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = output_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    result_index = _index_stage1_results(stage1_results_dir)

    exported_rows: list[dict[str, Any]] = []
    missing = 0
    for idx, record in enumerate(records, start=1):
        case_id = str(record.get("case_id") or Path(str(record["image_path"])).stem)
        result_path = result_index.get(case_id)
        if result_path is None:
            missing += 1
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        detection = result.get("detection") or {}
        case_dir = cases_dir / f"{idx:04d}_{case_id}"
        case_dir.mkdir(parents=True, exist_ok=True)

        image_target = case_dir / "image.png"
        heatmap_target = case_dir / "stage1_nfa_heatmap.png"
        pipeline_target = case_dir / "pipeline_result.json"
        shutil.copy2(Path(str(record["image_path"])), image_target)
        heatmap_source = result_path.parent / "stage1_nfa_heatmap.png"
        if heatmap_source.exists():
            shutil.copy2(heatmap_source, heatmap_target)
        pipeline_target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        exported_rows.append(
            {
                "rank": idx,
                "case_id": case_id,
                "source_coco_id": str(record.get("source_coco_id") or case_id),
                "family_label": "clean",
                "generator_subtype": str(record.get("generator_subtype") or "original"),
                "mask_type": str(record.get("mask_type") or "none"),
                "sample_type": "negative",
                "label": 0,
                "score": 1.0 - float(detection.get("tampered_probability", 0.0)),
                "detection_probability": float(detection.get("tampered_probability", 0.0)),
                "localization_iou": 0.0,
                "localization_pixel_f1": 0.0,
                "attribution_confidence": 0.0,
                "case_dir": str(case_dir.as_posix()),
                "image_path": str(image_target.as_posix()),
                "pipeline_result_path": str(pipeline_target.as_posix()),
                "stage1_heatmap_path": str(heatmap_target.as_posix()),
                "negative_sample_note": "clean/original negative sample for stage-1 detection demo; no GT tamper mask, localization, or attribution target.",
            }
        )

    _write_jsonl(output_dir / "manifest.jsonl", exported_rows)
    (output_dir / "selection.json").write_text(
        json.dumps(
            {
                "dataset_type": "negative_demo_cases",
                "description": "Clean/original negative samples exported for Stage-1 tamper detection demo.",
                "source_manifest": str(manifest_path),
                "stage1_results_dir": str(stage1_results_dir),
                "exported": len(exported_rows),
                "missing_stage1_results": missing,
                "label": 0,
                "sample_type": "negative",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"exported": len(exported_rows), "missing_stage1_results": missing}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records)
        + ("\n" if records else ""),
        encoding="utf-8",
    )


def _index_stage1_results(results_dir: Path) -> dict[str, Path]:
    index = {}
    for path in results_dir.rglob("stage1_detection_result.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        case_id = str(payload.get("case_id") or path.parent.name)
        index[case_id] = path
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description="Export clean negative Stage-1 results as a web demo dataset.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage1-results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/negative_demo_cases"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    summary = export_negative_demo_dataset(args.manifest, args.stage1_results_dir, args.output_dir, args.limit)
    print(f"exported={summary['exported']}")
    print(f"missing_stage1_results={summary['missing_stage1_results']}")
    print(f"output_dir={args.output_dir}")
    return 0 if summary["exported"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
