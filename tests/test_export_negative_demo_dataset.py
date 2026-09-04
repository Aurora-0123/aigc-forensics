import json
import tempfile
import unittest
from pathlib import Path

from scripts.export_negative_demo_dataset import export_negative_demo_dataset


class ExportNegativeDemoDatasetTests(unittest.TestCase):
    def test_exports_negative_cases_with_label_and_stage1_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "data" / "clean.png"
            image.parent.mkdir()
            image.write_text("image", encoding="utf-8")
            manifest = root / "negative.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "case_id": "clean-a",
                        "source_coco_id": "clean-a",
                        "image_path": str(image),
                        "family_label": "clean",
                        "generator_subtype": "original",
                        "mask_type": "none",
                        "label": 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            result_dir = root / "stage1" / "case_0000_clean-a"
            result_dir.mkdir(parents=True)
            (result_dir / "stage1_nfa_heatmap.png").write_text("heatmap", encoding="utf-8")
            (result_dir / "stage1_detection_result.json").write_text(
                json.dumps(
                    {
                        "case_id": "clean-a",
                        "label": 0,
                        "detection": {
                            "tampered_probability": 0.22,
                            "is_tampered": False,
                            "threshold": 0.5,
                            "latency_ms": 12,
                            "model_version": "nfa-vit-noise-detector",
                        },
                    }
                ),
                encoding="utf-8",
            )

            output = root / "negative_demo_cases"
            summary = export_negative_demo_dataset(manifest, root / "stage1", output)
            row = json.loads((output / "manifest.jsonl").read_text(encoding="utf-8"))
            image_exists = (output / "cases" / "0001_clean-a" / "image.png").exists()
            heatmap_exists = (output / "cases" / "0001_clean-a" / "stage1_nfa_heatmap.png").exists()
            result_exists = (output / "cases" / "0001_clean-a" / "pipeline_result.json").exists()

        self.assertEqual(summary["exported"], 1)
        self.assertEqual(row["sample_type"], "negative")
        self.assertEqual(row["label"], 0)
        self.assertEqual(row["family_label"], "clean")
        self.assertEqual(row["detection_probability"], 0.22)
        self.assertTrue(image_exists)
        self.assertTrue(heatmap_exists)
        self.assertTrue(result_exists)


if __name__ == "__main__":
    unittest.main()
