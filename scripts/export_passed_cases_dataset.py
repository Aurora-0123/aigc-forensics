from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export passed screening cases into a self-contained demo dataset.")
    parser.add_argument("--selection", type=Path, default=Path("artifacts/screening/all_passed_cases_full.json"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifests/candidates.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/passed_cases_604"))
    args = parser.parse_args()

    export_passed_cases(args.selection, args.manifest, args.output_dir)
    return 0


def export_passed_cases(selection_path: Path, manifest_path: Path, output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    cases_root = output_dir / "cases"
    cases_root.mkdir(parents=True)

    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = selection["selected_cases"]
    manifest = _load_manifest(manifest_path)

    (output_dir / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = []
    for item in selected:
        case_id = str(item["case_id"])
        if case_id not in manifest:
            raise RuntimeError(f"missing manifest case: {case_id}")
        row = manifest[case_id]
        result_path = Path(item["result_path"])
        result = json.loads(result_path.read_text(encoding="utf-8"))
        case_dir = cases_root / f"{int(item['rank']):04d}_{case_id}"
        case_dir.mkdir(parents=True)

        files = {
            "image.png": Path(row["image_path"]),
            "gt_mask.png": Path(row["ground_truth_mask_path"]),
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

        lines.append(
            json.dumps(
                {
                    "rank": int(item["rank"]),
                    "case_id": case_id,
                    "source_coco_id": item["source_coco_id"],
                    "family_label": item["family_label"],
                    "generator_subtype": item["generator_subtype"],
                    "mask_type": item["mask_type"],
                    "score": item["score"],
                    "detection_probability": item["detection_probability"],
                    "localization_iou": item["localization_iou"],
                    "localization_pixel_f1": item["localization_pixel_f1"],
                    "attribution_confidence": item["attribution_confidence"],
                    "case_dir": case_dir.as_posix(),
                    "image_path": copied["image.png"],
                    "ground_truth_mask_path": copied["gt_mask.png"],
                    "pipeline_result_path": copied["pipeline_result.json"],
                    "stage1_heatmap_path": copied["stage1_nfa_heatmap.png"],
                    "stage2_binary_mask_path": copied["stage2_mesorch_binary_mask.png"],
                    "stage2_probability_mask_path": copied["stage2_mesorch_probability_mask.png"],
                    "stage2_overlay_path": copied["stage2_mesorch_overlay.png"],
                },
                ensure_ascii=False,
            )
        )

    (output_dir / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"exported cases: {len(selected)}")
    print(f"output: {output_dir}")


def _load_manifest(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[str(row["case_id"])] = row
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
