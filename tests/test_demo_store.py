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
            detail = store.get_case("case-a")

        self.assertEqual(page["total"], 1)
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


def _row(case_id: str, family: str, mask_type: str, score: float) -> dict:
    return {
        "rank": 1,
        "case_id": case_id,
        "source_coco_id": f"source-{case_id}",
        "family_label": family,
        "generator_subtype": family.lower(),
        "mask_type": mask_type,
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
