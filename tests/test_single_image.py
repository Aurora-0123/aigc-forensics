import tempfile
import unittest
from pathlib import Path

from PIL import Image

from aigc_forensics.contracts import BoundingBox, FamilyLabel, LocalizationResult, PipelineThresholds
from aigc_forensics.single_image import (
    AttributionCheckpointAdapter,
    SmokeAttributionAdapter,
    build_attribution_adapter,
    build_single_case,
)


class SingleImagePipelineSupportTests(unittest.TestCase):
    def test_build_single_case_records_existing_image_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "image.png"
            mask_path = root / "mask.png"
            Image.new("RGB", (16, 8), (10, 20, 30)).save(image_path)
            Image.new("L", (16, 8), 255).save(mask_path)

            case = build_single_case(
                image_path=image_path,
                mask_path=mask_path,
                family_label=FamilyLabel.FLUX,
                generator_subtype="flux1dev",
            )

        self.assertEqual(case.image_width, 16)
        self.assertEqual(case.image_height, 8)
        self.assertEqual(case.family_label, FamilyLabel.FLUX)
        self.assertEqual(len(case.image_sha256), 64)
        self.assertEqual(len(case.mask_sha256), 64)

    def test_smoke_attribution_marks_itself_as_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "image.png"
            mask_path = root / "mask.png"
            Image.new("RGB", (16, 16), (10, 20, 30)).save(image_path)
            Image.new("L", (16, 16), 255).save(mask_path)
            case = build_single_case(image_path, mask_path, FamilyLabel.SD2, "sd2")
            localization = LocalizationResult(
                probability_mask_path=str(mask_path),
                binary_mask_path=str(mask_path),
                overlay_path=str(mask_path),
                bounding_boxes=[BoundingBox(x=1, y=2, width=3, height=4)],
                predicted_area_ratio=0.5,
                postprocess_version="test",
                latency_ms=1,
                model_version="mesorch-test",
            )

            result = SmokeAttributionAdapter().attribute(case, str(mask_path), localization, PipelineThresholds.defaults())

        self.assertEqual(result.predicted_family, FamilyLabel.SD2)
        self.assertEqual(result.model_version, "smoke-attribution-fallback")
        self.assertEqual(result.crop_bbox, localization.bounding_boxes[0])

    def test_build_attribution_adapter_uses_checkpoint_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "assets" / "checkpoints" / "attribution" / "mask_family_attributor.pth"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"placeholder")

            adapter = build_attribution_adapter(root)

        self.assertIsInstance(adapter, AttributionCheckpointAdapter)

    def test_build_attribution_adapter_falls_back_when_checkpoint_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = build_attribution_adapter(Path(tmp))

        self.assertIsInstance(adapter, SmokeAttributionAdapter)


if __name__ == "__main__":
    unittest.main()
