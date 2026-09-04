import json
import tempfile
import unittest
from pathlib import Path

from backend.aigc_forensics_api.demo_store import DemoDatasetStore


class DemoDatasetStoreTests(unittest.TestCase):
    def test_loads_passed_cases_and_resolves_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "passed_cases_604"
            case_dir = root / "cases" / "0001_case-a"
            case_dir.mkdir(parents=True)
            for name in [
                "image.png",
                "gt_mask.png",
                "pipeline_result.json",
                "stage1_nfa_heatmap.png",
                "stage2_mesorch_binary_mask.png",
                "stage2_mesorch_probability_mask.png",
                "stage2_mesorch_overlay.png",
            ]:
                (case_dir / name).write_text("x", encoding="utf-8")
            (case_dir / "pipeline_result.json").write_text(
                json.dumps(
                    {
                        "case_id": "case-a",
                        "detection": {"model_version": "nfa-vit-noise-detector"},
                        "localization": {"model_version": "mesorch-98"},
                        "attribution": {"model_version": "mask-family-attributor:mask_family_attributor.pth"},
                    }
                ),
                encoding="utf-8",
            )
            (root / "selection.json").write_text(
                json.dumps({"thresholds": {"detection_probability": 0.8}, "selected_cases": []}),
                encoding="utf-8",
            )
            (root / "manifest.jsonl").write_text(
                json.dumps(
                    {
                        "rank": 1,
                        "case_id": "case-a",
                        "source_coco_id": "source-a",
                        "family_label": "FLUX",
                        "generator_subtype": "flux1filldev",
                        "mask_type": "bbox",
                        "score": 4.9,
                        "detection_probability": 0.91,
                        "localization_iou": 0.99,
                        "localization_pixel_f1": 0.99,
                        "attribution_confidence": 0.95,
                        "case_dir": str(case_dir),
                        "image_path": str(case_dir / "image.png"),
                        "ground_truth_mask_path": str(case_dir / "gt_mask.png"),
                        "pipeline_result_path": str(case_dir / "pipeline_result.json"),
                        "stage1_heatmap_path": str(case_dir / "stage1_nfa_heatmap.png"),
                        "stage2_binary_mask_path": str(case_dir / "stage2_mesorch_binary_mask.png"),
                        "stage2_probability_mask_path": str(case_dir / "stage2_mesorch_probability_mask.png"),
                        "stage2_overlay_path": str(case_dir / "stage2_mesorch_overlay.png"),
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            store = DemoDatasetStore(root)
            page = store.list_cases(family="FLUX", page=1, page_size=10)
            positive_page = store.list_cases(sample_type="positive", page=1, page_size=10)
            detail = store.get_case("case-a")

        self.assertEqual(page["total"], 1)
        self.assertEqual(positive_page["total"], 1)
        self.assertEqual(page["items"][0]["case_id"], "case-a")
        self.assertEqual(detail["assets"]["image"], "/api/assets/case-a/image")
        self.assertEqual(detail["pipeline_result"]["case_id"], "case-a")
        self.assertEqual(store.resolve_asset_path("case-a", "stage2_overlay").name, "stage2_mesorch_overlay.png")

    def test_stats_include_family_and_mask_distributions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(_row("a", "SD2", "bbox", 0.9)),
                        json.dumps(_row("b", "FLUX", "segm", 0.8)),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            stats = DemoDatasetStore(root).stats()

        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["families"], {"FLUX": 1, "SD2": 1})
        self.assertEqual(stats["mask_types"], {"bbox": 1, "segm": 1})
        self.assertEqual(stats["thresholds"], {})

    def test_negative_cases_can_omit_stage2_and_stage3_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case_dir = root / "cases" / "0001_clean-a"
            case_dir.mkdir(parents=True)
            (case_dir / "image.png").write_text("image", encoding="utf-8")
            (case_dir / "stage1_nfa_heatmap.png").write_text("heatmap", encoding="utf-8")
            (case_dir / "pipeline_result.json").write_text(
                json.dumps(
                    {
                        "case_id": "clean-a",
                        "status": "not_tampered",
                        "detection": {
                            "tampered_probability": 0.22,
                            "is_tampered": False,
                            "model_version": "nfa-vit-noise-detector",
                        },
                    }
                ),
                encoding="utf-8",
            )
            (root / "manifest.jsonl").write_text(
                json.dumps(
                    {
                        "rank": 1,
                        "case_id": "clean-a",
                        "source_coco_id": "clean-a",
                        "family_label": "clean",
                        "generator_subtype": "original",
                        "mask_type": "none",
                        "sample_type": "negative",
                        "label": 0,
                        "score": 0.78,
                        "detection_probability": 0.22,
                        "case_dir": str(case_dir),
                        "image_path": str(case_dir / "image.png"),
                        "pipeline_result_path": str(case_dir / "pipeline_result.json"),
                        "stage1_heatmap_path": str(case_dir / "stage1_nfa_heatmap.png"),
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            store = DemoDatasetStore(root)
            detail = store.get_case("clean-a")
            stats = store.stats()
            negative_page = store.list_cases(sample_type="negative", page=1, page_size=10)

        self.assertEqual(stats["families"], {"clean": 1})
        self.assertEqual(negative_page["total"], 1)
        self.assertEqual(detail["sample_type"], "negative")
        self.assertEqual(detail["assets"]["image"], "/api/assets/clean-a/image")
        self.assertEqual(detail["assets"]["stage1_heatmap"], "/api/assets/clean-a/stage1_heatmap")
        self.assertNotIn("gt_mask", detail["assets"])
        self.assertNotIn("stage2_overlay", detail["assets"])

    def test_stats_performance_metrics_exclude_negative_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            positive = _row("positive-a", "SD2", "bbox", 1.0)
            negative = {
                **_row("negative-a", "clean", "none", 0.0),
                "sample_type": "negative",
                "label": 0,
                "detection_probability": 0.1,
                "localization_iou": 0.0,
                "localization_pixel_f1": 0.0,
                "attribution_confidence": 0.0,
            }
            (root / "manifest.jsonl").write_text(
                json.dumps(positive) + "\n" + json.dumps(negative) + "\n",
                encoding="utf-8",
            )

            stats = DemoDatasetStore(root).stats()

        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["sample_types"], {"negative": 1, "positive": 1})
        self.assertEqual(stats["detection_probability"]["avg"], 0.9)
        self.assertEqual(stats["localization_iou"]["avg"], 0.8)
        self.assertEqual(stats["localization_pixel_f1"]["avg"], 0.85)
        self.assertEqual(stats["attribution_confidence"]["avg"], 0.95)


def _row(case_id: str, family: str, mask_type: str, score: float) -> dict:
    return {
        "rank": 1,
        "case_id": case_id,
        "source_coco_id": f"source-{case_id}",
        "family_label": family,
        "generator_subtype": family.lower(),
        "mask_type": mask_type,
        "sample_type": "positive",
        "label": 1,
        "score": score,
        "detection_probability": 0.9,
        "localization_iou": 0.8,
        "localization_pixel_f1": 0.85,
        "attribution_confidence": 0.95,
        "case_dir": f"cases/{case_id}",
        "image_path": f"cases/{case_id}/image.png",
        "ground_truth_mask_path": f"cases/{case_id}/gt_mask.png",
        "pipeline_result_path": f"cases/{case_id}/pipeline_result.json",
        "stage1_heatmap_path": f"cases/{case_id}/stage1_nfa_heatmap.png",
        "stage2_binary_mask_path": f"cases/{case_id}/stage2_mesorch_binary_mask.png",
        "stage2_probability_mask_path": f"cases/{case_id}/stage2_mesorch_probability_mask.png",
        "stage2_overlay_path": f"cases/{case_id}/stage2_mesorch_overlay.png",
    }


if __name__ == "__main__":
    unittest.main()
