import unittest

from aigc_forensics.adapters.base import AttributionAdapter, DetectionAdapter, LocalizationAdapter
from aigc_forensics.contracts import (
    AttributionResult,
    BoundingBox,
    CaseManifestRecord,
    DetectionResult,
    FamilyLabel,
    LocalizationResult,
    PipelineThresholds,
)
from aigc_forensics.pipeline import PipelineRunner


def make_case() -> CaseManifestRecord:
    return CaseManifestRecord.from_dict(
        {
            "case_id": "case-001",
            "source_coco_id": "0000001",
            "split": "training",
            "image_path": "data/tgif/sd2-sp/training/a.png",
            "ground_truth_mask_path": "data/tgif/masks/gt.png",
            "family_label": "SD2",
            "generator_subtype": "sd2",
            "mask_type": "bbox",
            "generation_variant": "0",
            "image_width": 512,
            "image_height": 512,
            "ground_truth_area_ratio": 0.12,
            "image_sha256": "a" * 64,
            "mask_sha256": "b" * 64,
        }
    )


class StaticDetector(DetectionAdapter):
    def __init__(self, probability: float):
        self.probability = probability

    def detect(self, case: CaseManifestRecord, thresholds: PipelineThresholds) -> DetectionResult:
        return DetectionResult(
            tampered_probability=self.probability,
            is_tampered=self.probability >= thresholds.detection_probability,
            threshold=thresholds.detection_probability,
            explanation_heatmap_path="artifacts/heatmap.png",
            latency_ms=10,
            model_version="detector-test",
        )


class StaticLocalizer(LocalizationAdapter):
    def __init__(self):
        self.called = False

    def localize(self, case: CaseManifestRecord, thresholds: PipelineThresholds) -> LocalizationResult:
        self.called = True
        return LocalizationResult(
            probability_mask_path="artifacts/probability.png",
            binary_mask_path="artifacts/predicted-binary.png",
            overlay_path="artifacts/overlay.png",
            bounding_boxes=[BoundingBox(x=1, y=2, width=30, height=40)],
            predicted_area_ratio=0.13,
            postprocess_version="postprocess-test",
            latency_ms=20,
            model_version="localizer-test",
            pixel_iou=0.8,
            pixel_f1=0.85,
        )


class SpyAttributor(AttributionAdapter):
    def __init__(self):
        self.received_mask_path = None

    def attribute(
        self,
        case: CaseManifestRecord,
        predicted_mask_path: str,
        localization: LocalizationResult,
        thresholds: PipelineThresholds,
    ) -> AttributionResult:
        self.received_mask_path = predicted_mask_path
        return AttributionResult(
            predicted_family=FamilyLabel.SD2,
            confidence=0.91,
            class_probabilities={
                FamilyLabel.SD2: 0.91,
                FamilyLabel.FLUX: 0.04,
                FamilyLabel.FIREFLY: 0.05,
            },
            crop_bbox=localization.bounding_boxes[0],
            context_crop_path="artifacts/context.png",
            masked_crop_path="artifacts/masked.png",
            latency_ms=30,
            model_version="attributor-test",
        )


class PipelineTests(unittest.TestCase):
    def test_attribution_receives_predicted_mask_not_ground_truth_mask(self):
        localizer = StaticLocalizer()
        attributor = SpyAttributor()
        runner = PipelineRunner(StaticDetector(0.95), localizer, attributor)

        result = runner.run(make_case())

        self.assertEqual(result.status, "attributed")
        self.assertEqual(attributor.received_mask_path, "artifacts/predicted-binary.png")
        self.assertNotEqual(attributor.received_mask_path, make_case().ground_truth_mask_path)

    def test_detection_gate_stops_later_stages(self):
        localizer = StaticLocalizer()
        attributor = SpyAttributor()
        runner = PipelineRunner(StaticDetector(0.1), localizer, attributor)

        result = runner.run(make_case())

        self.assertEqual(result.status, "not_tampered")
        self.assertFalse(localizer.called)
        self.assertIsNone(result.localization)
        self.assertIsNone(result.attribution)


if __name__ == "__main__":
    unittest.main()
