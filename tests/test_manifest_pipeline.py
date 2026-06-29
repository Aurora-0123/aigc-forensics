import json
import tempfile
import unittest
from pathlib import Path

from aigc_forensics.contracts import CaseManifestRecord
from aigc_forensics.manifest_pipeline import ManifestPipelineConfig, run_manifest_cases


def make_case(case_id: str) -> CaseManifestRecord:
    return CaseManifestRecord.from_dict(
        {
            "case_id": case_id,
            "source_coco_id": case_id,
            "split": "testing",
            "image_path": f"data/{case_id}.png",
            "ground_truth_mask_path": f"data/{case_id}_mask.png",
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


class ManifestPipelineTests(unittest.TestCase):
    def test_resume_skips_existing_results_and_limit_counts_attempted_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            existing = output_dir / "case_0000_case-a"
            existing.mkdir()
            (existing / "pipeline_result.json").write_text("{}", encoding="utf-8")
            calls = []

            def runner(case, case_output_dir):
                calls.append(case.case_id)
                case_output_dir.mkdir(parents=True, exist_ok=True)
                (case_output_dir / "pipeline_result.json").write_text("{}", encoding="utf-8")

            summary = run_manifest_cases(
                [make_case("case-a"), make_case("case-b"), make_case("case-c")],
                ManifestPipelineConfig(output_dir=output_dir, limit=2, resume=True),
                runner,
            )

        self.assertEqual(calls, ["case-b"])
        self.assertEqual(summary.selected, 2)
        self.assertEqual(summary.succeeded, 1)
        self.assertEqual(summary.skipped, 1)
        self.assertEqual(summary.failed, 0)

    def test_failures_are_recorded_as_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)

            def runner(case, case_output_dir):
                raise RuntimeError("boom")

            summary = run_manifest_cases(
                [make_case("case-a")],
                ManifestPipelineConfig(output_dir=output_dir),
                runner,
            )
            failed_path = output_dir / "failed_cases.jsonl"
            failed = json.loads(failed_path.read_text(encoding="utf-8"))

        self.assertEqual(summary.failed, 1)
        self.assertEqual(failed["case_id"], "case-a")
        self.assertIn("boom", failed["error"])

    def test_progress_callback_reports_skipped_succeeded_and_failed_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            existing = output_dir / "case_0000_case-a"
            existing.mkdir()
            (existing / "pipeline_result.json").write_text("{}", encoding="utf-8")
            events = []

            def runner(case, case_output_dir):
                if case.case_id == "case-c":
                    raise RuntimeError("boom")
                case_output_dir.mkdir(parents=True, exist_ok=True)
                (case_output_dir / "pipeline_result.json").write_text("{}", encoding="utf-8")

            summary = run_manifest_cases(
                [make_case("case-a"), make_case("case-b"), make_case("case-c")],
                ManifestPipelineConfig(output_dir=output_dir, resume=True),
                runner,
                progress=lambda current, total, case, status: events.append((current, total, case.case_id, status)),
            )

        self.assertEqual(summary.selected, 3)
        self.assertEqual(events, [(1, 3, "case-a", "skipped"), (2, 3, "case-b", "succeeded"), (3, 3, "case-c", "failed")])


if __name__ == "__main__":
    unittest.main()
