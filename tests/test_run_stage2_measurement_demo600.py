import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.run_stage2_measurement_demo600 import (
    Stage2MeasurementConfig,
    build_step_commands,
    validate_demo_dataset,
)


def write_demo_case(root: Path, rank: int, case_id: str) -> dict[str, object]:
    case_dir = root / "artifacts" / "demo_balanced_cases" / "cases" / f"{rank:04d}_{case_id}"
    case_dir.mkdir(parents=True)
    image_path = case_dir / "image.png"
    mask_path = case_dir / "gt_mask.png"
    Image.new("RGB", (8, 8), color=(rank, 0, 0)).save(image_path)
    Image.new("L", (8, 8), color=255).save(mask_path)
    return {
        "case_id": case_id,
        "family_label": "SD2",
        "generator_subtype": "sd2",
        "mask_type": "bbox",
        "image_path": image_path.relative_to(root).as_posix(),
        "ground_truth_mask_path": mask_path.relative_to(root).as_posix(),
        "ground_truth_area_ratio": 1.0,
    }


class Stage2MeasurementDemo600Tests(unittest.TestCase):
    def test_validate_demo_dataset_accepts_demo_balanced_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            demo_dir = root / "artifacts" / "demo_balanced_cases"
            records = [write_demo_case(root, 1, "case-a"), write_demo_case(root, 2, "case-b")]
            (demo_dir / "manifest.jsonl").write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )

            summary = validate_demo_dataset(root, demo_dir, expected_count=2)

        self.assertEqual(summary.manifest_path, demo_dir / "manifest.jsonl")
        self.assertEqual(summary.total, 2)
        self.assertEqual(summary.families, {"SD2": 2})

    def test_validate_demo_dataset_rejects_full_data_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            demo_dir = root / "artifacts" / "demo_balanced_cases"
            demo_dir.mkdir(parents=True)
            (demo_dir / "manifest.jsonl").write_text(
                json.dumps(
                    {
                        "case_id": "bad",
                        "family_label": "SD2",
                        "image_path": "data/tgif/sd2-sp/testing/bad.png",
                        "ground_truth_mask_path": "data/tgif/masks/bad.png",
                        "ground_truth_area_ratio": 0.2,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(SystemExit, "full data directory"):
                validate_demo_dataset(root, demo_dir, expected_count=1, allow_missing_files=True)

    def test_build_step_commands_use_demo_manifest_only(self):
        config = Stage2MeasurementConfig(
            manifest_path=Path("artifacts/demo_balanced_cases/manifest.jsonl"),
            pipeline_dir=Path("artifacts/stage2_pipeline_demo600"),
            measurement_dir=Path("artifacts/stage2_measurement_demo600"),
            output_zip=Path("artifacts/stage2_measurement_demo600_download.zip"),
            iou_threshold=0.5,
            f1_threshold=0.75,
            resume=True,
            progress="plain",
            reuse_pipeline_results=False,
            image_size=512,
            mesorch_threshold=0.5,
        )

        commands = build_step_commands(config)
        flattened = " ".join(" ".join(command) for command in commands).replace("\\", "/")

        self.assertIn("artifacts/demo_balanced_cases/manifest.jsonl", flattened)
        self.assertIn("scripts/run_manifest_pipeline.py", flattened)
        self.assertIn("scripts/summarize_stage2_localization.py", flattened)
        self.assertNotIn(" data", flattened)


if __name__ == "__main__":
    unittest.main()
