import unittest
import json
import tempfile
from pathlib import Path

from aigc_forensics.contracts import FamilyLabel, PipelineThresholds
from aigc_forensics.manifest import write_jsonl_manifest
from aigc_forensics.screening import (
    ScreeningRecord,
    load_screening_records_from_pipeline_results,
    select_success_cases,
    select_top_success_cases,
    write_selected_cases_json,
)


class ScreeningTests(unittest.TestCase):
    def test_success_selection_applies_all_four_gates(self):
        thresholds = PipelineThresholds.defaults()
        records = [
            ScreeningRecord("good", "coco-1", FamilyLabel.SD2, "sd2", "bbox", 0.90, 0.70, 0.80, FamilyLabel.SD2, 0.80, 100),
            ScreeningRecord("low-det", "coco-2", FamilyLabel.SD2, "sd2", "bbox", 0.79, 0.90, 0.90, FamilyLabel.SD2, 0.90, 100),
            ScreeningRecord("wrong-family", "coco-3", FamilyLabel.FLUX, "flux1dev", "bbox", 0.90, 0.90, 0.90, FamilyLabel.SD2, 0.90, 100),
        ]

        selected = select_success_cases(records, thresholds, limit=500)

        self.assertEqual([record.case_id for record in selected], ["good"])

    def test_success_selection_is_deterministic_and_limited(self):
        thresholds = PipelineThresholds.defaults()
        records = [
            ScreeningRecord(
                f"case-{idx:03d}",
                f"coco-{idx:03d}",
                FamilyLabel.FLUX,
                "flux1schnell",
                "segm",
                0.99,
                0.99,
                0.99,
                FamilyLabel.FLUX,
                0.99,
                idx,
            )
            for idx in range(10)
        ]

        selected = select_success_cases(reversed(records), thresholds, limit=3)

        self.assertEqual([record.case_id for record in selected], ["case-000", "case-001", "case-002"])

    def test_top_success_selection_preserves_quality_order(self):
        thresholds = PipelineThresholds.defaults()
        weaker = ScreeningRecord("weaker", "coco-1", FamilyLabel.SD2, "sd2", "bbox", 0.90, 0.70, 0.80, FamilyLabel.SD2, 0.80, 100)
        stronger = ScreeningRecord("stronger", "coco-2", FamilyLabel.SD2, "sd2", "bbox", 0.99, 0.95, 0.96, FamilyLabel.SD2, 0.95, 200)

        selected = select_top_success_cases([weaker, stronger], thresholds, limit=2)

        self.assertEqual([record.case_id for record in selected], ["stronger", "weaker"])

    def test_loads_screening_records_from_pipeline_results_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "candidates.jsonl"
            case = _case("case-a")
            write_jsonl_manifest([case], manifest)
            result_dir = root / "full_pipeline" / "case_0000_case-a"
            result_dir.mkdir(parents=True)
            (result_dir / "pipeline_result.json").write_text(
                json.dumps(
                    {
                        "case_id": "case-a",
                        "status": "attributed",
                        "detection": {"tampered_probability": 0.91},
                        "localization": {"pixel_iou": 0.75, "pixel_f1": 0.82},
                        "attribution": {"predicted_family": "SD2", "confidence": 0.88},
                        "total_latency_ms": 123,
                    }
                ),
                encoding="utf-8",
            )

            records = load_screening_records_from_pipeline_results(result_dir.parent, manifest)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].case_id, "case-a")
        self.assertEqual(records[0].source_coco_id, "source-a")
        self.assertEqual(records[0].localization_pixel_f1, 0.82)

    def test_writes_selected_cases_with_metadata_rank_score_and_artifact_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "selected.json"
            record = ScreeningRecord("case-a", "source-a", FamilyLabel.SD2, "sd2", "bbox", 0.91, 0.75, 0.82, FamilyLabel.SD2, 0.88, 123)

            write_selected_cases_json([record], PipelineThresholds.defaults(), output, results_dir=Path("artifacts/full_pipeline"))
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["thresholds"]["detection_probability"], 0.8)
        self.assertEqual(payload["selected_cases"][0]["rank"], 1)
        self.assertEqual(payload["selected_cases"][0]["case_id"], "case-a")
        self.assertIn("score", payload["selected_cases"][0])
        self.assertEqual(payload["selected_cases"][0]["result_path"], "artifacts/full_pipeline/case-a/pipeline_result.json")


def _case(case_id):
    from aigc_forensics.contracts import CaseManifestRecord

    return CaseManifestRecord.from_dict(
        {
            "case_id": case_id,
            "source_coco_id": "source-a",
            "split": "testing",
            "image_path": "data/image.png",
            "ground_truth_mask_path": "data/mask.png",
            "family_label": "SD2",
            "generator_subtype": "sd2",
            "mask_type": "bbox",
            "generation_variant": "0",
            "image_width": 512,
            "image_height": 512,
            "ground_truth_area_ratio": 0.1,
            "image_sha256": "a" * 64,
            "mask_sha256": "b" * 64,
        }
    )


if __name__ == "__main__":
    unittest.main()
