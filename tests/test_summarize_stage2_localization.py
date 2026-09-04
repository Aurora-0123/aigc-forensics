import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_stage2_localization import _load_records


class SummarizeStage2LocalizationTests(unittest.TestCase):
    def test_load_records_reads_pipeline_localization_and_manifest_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "case_id": "case-a",
                        "family_label": "Firefly",
                        "generator_subtype": "firefly",
                        "mask_type": "freeform",
                        "ground_truth_area_ratio": 0.20,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            result_dir = root / "results" / "case_0000_case-a"
            result_dir.mkdir(parents=True)
            (result_dir / "pipeline_result.json").write_text(
                json.dumps(
                    {
                        "case_id": "case-a",
                        "status": "attributed",
                        "localization": {
                            "pixel_iou": 0.72,
                            "pixel_f1": 0.84,
                            "predicted_area_ratio": 0.18,
                            "latency_ms": 1234,
                            "model_version": "mesorch-98",
                            "postprocess_version": "threshold-0.50",
                            "binary_mask_path": "stage2_mesorch_binary_mask.png",
                            "probability_mask_path": "stage2_mesorch_probability_mask.png",
                            "overlay_path": "stage2_mesorch_overlay.png",
                        },
                    }
                ),
                encoding="utf-8",
            )

            records = _load_records(root / "results", [manifest])

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].case_id, "case-a")
        self.assertEqual(records[0].family_label, "Firefly")
        self.assertEqual(records[0].pixel_iou, 0.72)
        self.assertEqual(records[0].pixel_f1, 0.84)
        self.assertEqual(records[0].ground_truth_area_ratio, 0.20)


if __name__ == "__main__":
    unittest.main()
