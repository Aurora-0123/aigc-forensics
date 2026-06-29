from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_LABELS = ["SD2", "Firefly", "FLUX"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a class-balanced offline demo dataset from full pipeline results.")
    parser.add_argument("--results-dir", type=Path, default=Path("artifacts/full_pipeline_formal_attr"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifests/candidates.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/demo_balanced_cases"))
    parser.add_argument("--per-family", type=int, default=200)
    parser.add_argument("--labels", nargs="+", default=DEFAULT_LABELS)
    parser.add_argument("--require-correct-family", action="store_true")
    args = parser.parse_args()

    export_balanced_dataset(
        results_dir=args.results_dir,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        per_family=args.per_family,
        labels=args.labels,
        require_correct_family=args.require_correct_family,
    )
    return 0


def export_balanced_dataset(
    results_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    per_family: int,
    labels: list[str],
    require_correct_family: bool,
) -> None:
    manifest = _load_manifest(manifest_path)
    records = []
    for result_path in sorted(results_dir.rglob("pipeline_result.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        case_id = str(result.get("case_id"))
        if case_id not in manifest:
            continue
        case = manifest[case_id]
        record = _build_record(case, result, result_path)
        if require_correct_family and record["predicted_family"] != record["family_label"]:
            continue
        records.append(record)

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_family[record["family_label"]].append(record)

    selected = []
    for label in labels:
        family_records = sorted(
            by_family.get(label, []),
            key=lambda item: (-float(item["score"]), -float(item["localization_pixel_f1"]), item["case_id"]),
        )
        selected.extend(family_records[:per_family])

    selected.sort(key=lambda item: (labels.index(item["family_label"]) if item["family_label"] in labels else 999, -item["score"], item["case_id"]))
    for rank, item in enumerate(selected, start=1):
        item["rank"] = rank

    _copy_dataset(selected, manifest, output_dir)
    counts = {label: sum(1 for item in selected if item["family_label"] == label) for label in labels}
    print(f"exported cases: {len(selected)}")
    print(f"counts: {counts}")
    print(f"output: {output_dir}")


def _build_record(case: dict[str, Any], result: dict[str, Any], result_path: Path) -> dict[str, Any]:
    detection = result.get("detection") or {}
    localization = result.get("localization") or {}
    attribution = result.get("attribution") or {}
    detection_probability = float(detection.get("tampered_probability") or 0.0)
    localization_iou = float(localization.get("pixel_iou") or 0.0)
    localization_pixel_f1 = float(localization.get("pixel_f1") or 0.0)
    attribution_confidence = float(attribution.get("confidence") or 0.0)
    correct_bonus = 1.0 if str(attribution.get("predicted_family")) == str(case["family_label"]) else 0.0
    score = (
        correct_bonus * 5.0
        + detection_probability
        + localization_iou
        + localization_pixel_f1
        + attribution_confidence
    )
    return {
        "rank": 0,
        "case_id": str(case["case_id"]),
        "source_coco_id": str(case["source_coco_id"]),
        "family_label": str(case["family_label"]),
        "generator_subtype": str(case["generator_subtype"]),
        "mask_type": str(case["mask_type"]),
        "score": score,
        "detection_probability": detection_probability,
        "localization_iou": localization_iou,
        "localization_pixel_f1": localization_pixel_f1,
        "predicted_family": str(attribution.get("predicted_family", "")),
        "attribution_confidence": attribution_confidence,
        "result_path": result_path.as_posix(),
    }


def _copy_dataset(selected: list[dict[str, Any]], manifest: dict[str, dict[str, Any]], output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    cases_root = output_dir / "cases"
    cases_root.mkdir(parents=True)

    lines = []
    for item in selected:
        case_id = item["case_id"]
        case = manifest[case_id]
        result_path = Path(item["result_path"])
        result = json.loads(result_path.read_text(encoding="utf-8"))
        case_dir = cases_root / f"{int(item['rank']):04d}_{case_id}"
        case_dir.mkdir(parents=True)

        files = {
            "image.png": Path(case["image_path"]),
            "gt_mask.png": Path(case["ground_truth_mask_path"]),
            "pipeline_result.json": result_path,
            "stage1_nfa_heatmap.png": Path(result["detection"]["explanation_heatmap_path"]),
            "stage2_mesorch_binary_mask.png": Path(result["localization"]["binary_mask_path"]),
            "stage2_mesorch_probability_mask.png": Path(result["localization"]["probability_mask_path"]),
            "stage2_mesorch_overlay.png": Path(result["localization"]["overlay_path"]),
        }
        copied = {}
        for name, source in files.items():
            if not source.exists():
                raise FileNotFoundError(f"{case_id}: missing {source}")
            target = case_dir / name
            shutil.copy2(source, target)
            copied[name] = target.as_posix()

        row = dict(item)
        row.update(
            {
                "case_dir": case_dir.as_posix(),
                "image_path": copied["image.png"],
                "ground_truth_mask_path": copied["gt_mask.png"],
                "pipeline_result_path": copied["pipeline_result.json"],
                "stage1_heatmap_path": copied["stage1_nfa_heatmap.png"],
                "stage2_binary_mask_path": copied["stage2_mesorch_binary_mask.png"],
                "stage2_probability_mask_path": copied["stage2_mesorch_probability_mask.png"],
                "stage2_overlay_path": copied["stage2_mesorch_overlay.png"],
            }
        )
        lines.append(json.dumps(row, ensure_ascii=False))

    selection = {
        "dataset_type": "balanced_demo",
        "selection_rule": "top score per family from full pipeline results",
        "selected_cases": selected,
    }
    output_dir.joinpath("selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_dir.joinpath("manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row["case_id"])] = row
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
