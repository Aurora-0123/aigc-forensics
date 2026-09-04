import unittest

from aigc_forensics.stage2_metrics import (
    Stage2LocalizationRecord,
    compute_stage2_summary,
    threshold_curve,
)


class Stage2MetricsTests(unittest.TestCase):
    def test_compute_summary_reports_localization_quality(self):
        records = [
            Stage2LocalizationRecord(
                case_id="case-a",
                family_label="SD2",
                generator_subtype="sd2",
                mask_type="bbox",
                pixel_iou=0.80,
                pixel_f1=0.90,
                predicted_area_ratio=0.20,
                ground_truth_area_ratio=0.25,
                latency_ms=100,
            ),
            Stage2LocalizationRecord(
                case_id="case-b",
                family_label="FLUX",
                generator_subtype="flux",
                mask_type="freeform",
                pixel_iou=0.40,
                pixel_f1=0.55,
                predicted_area_ratio=0.10,
                ground_truth_area_ratio=0.20,
                latency_ms=300,
            ),
        ]

        summary = compute_stage2_summary(records, iou_threshold=0.5, f1_threshold=0.75)

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["valid_localization_count"], 2)
        self.assertEqual(summary["mean_iou"], 0.60)
        self.assertEqual(summary["median_iou"], 0.60)
        self.assertEqual(summary["mean_pixel_f1"], 0.725)
        self.assertEqual(summary["iou_pass_rate"], 0.5)
        self.assertEqual(summary["pixel_f1_pass_rate"], 0.5)
        self.assertEqual(summary["both_thresholds_pass_rate"], 0.5)
        self.assertAlmostEqual(summary["mean_area_ratio_abs_error"], 0.075)
        self.assertEqual(summary["mean_latency_ms"], 200.0)

    def test_threshold_curve_counts_iou_and_f1_pass_rates(self):
        records = [
            Stage2LocalizationRecord("a", "SD2", "sd2", "bbox", 0.90, 0.95, 0.10, 0.10, 10),
            Stage2LocalizationRecord("b", "SD2", "sd2", "bbox", 0.50, 0.70, 0.10, 0.10, 10),
            Stage2LocalizationRecord("c", "SD2", "sd2", "bbox", 0.20, 0.40, 0.10, 0.10, 10),
        ]

        rows = threshold_curve(records, thresholds=[0.5])

        self.assertEqual(rows, [{"threshold": 0.5, "iou_pass_rate": 2 / 3, "pixel_f1_pass_rate": 2 / 3}])


if __name__ == "__main__":
    unittest.main()
