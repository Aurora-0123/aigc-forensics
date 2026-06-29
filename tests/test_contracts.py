import unittest

from aigc_forensics.contracts import CaseManifestRecord, FamilyLabel, PipelineThresholds


class ContractTests(unittest.TestCase):
    def test_case_manifest_accepts_approved_families(self):
        record = CaseManifestRecord.from_dict(
            {
                "case_id": "case-001",
                "source_coco_id": "0000001",
                "split": "training",
                "image_path": "data/tgif/sd2-sp/training/a.png",
                "ground_truth_mask_path": "data/tgif/masks/a_mask.png",
                "family_label": "FLUX",
                "generator_subtype": "flux1dev",
                "mask_type": "bbox",
                "generation_variant": "0",
                "image_width": 512,
                "image_height": 512,
                "ground_truth_area_ratio": 0.12,
                "image_sha256": "a" * 64,
                "mask_sha256": "b" * 64,
            }
        )

        self.assertEqual(record.family_label, FamilyLabel.FLUX)
        self.assertEqual(record.generator_subtype, "flux1dev")

    def test_case_manifest_rejects_sdxl(self):
        payload = {
            "case_id": "case-002",
            "source_coco_id": "0000002",
            "split": "testing",
            "image_path": "data/tgif/sdxl-sp/testing/a.png",
            "ground_truth_mask_path": "data/tgif/masks/a_mask.png",
            "family_label": "SDXL",
            "generator_subtype": "sdxl",
            "mask_type": "segm",
            "generation_variant": "0",
            "image_width": 512,
            "image_height": 512,
            "ground_truth_area_ratio": 0.1,
            "image_sha256": "c" * 64,
            "mask_sha256": "d" * 64,
        }

        with self.assertRaises(ValueError):
            CaseManifestRecord.from_dict(payload)

    def test_thresholds_match_approved_initial_gates(self):
        thresholds = PipelineThresholds.defaults()

        self.assertEqual(thresholds.detection_probability, 0.80)
        self.assertEqual(thresholds.localization_iou, 0.60)
        self.assertEqual(thresholds.localization_pixel_f1, 0.75)
        self.assertEqual(thresholds.attribution_confidence, 0.70)


if __name__ == "__main__":
    unittest.main()
