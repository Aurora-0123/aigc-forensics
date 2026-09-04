import json
import tempfile
import unittest
from pathlib import Path

from scripts.combine_demo_datasets import combine_demo_datasets


class CombineDemoDatasetsTests(unittest.TestCase):
    def test_combines_positive_and_negative_manifests_with_unique_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            positive = root / "demo_balanced_cases"
            negative = root / "negative_demo_cases"
            positive.mkdir()
            negative.mkdir()
            (positive / "manifest.jsonl").write_text(json.dumps(_row("pos-a", "positive", 1)) + "\n", encoding="utf-8")
            (negative / "manifest.jsonl").write_text(json.dumps(_row("neg-a", "negative", 0)) + "\n", encoding="utf-8")

            output = root / "web_demo_cases"
            summary = combine_demo_datasets([positive, negative], output)
            rows = [
                json.loads(line)
                for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        self.assertEqual(summary["total"], 2)
        self.assertEqual([row["rank"] for row in rows], [1, 2])
        self.assertEqual([row["sample_type"] for row in rows], ["positive", "negative"])


def _row(case_id: str, sample_type: str, label: int) -> dict:
    return {
        "rank": 9,
        "case_id": case_id,
        "source_coco_id": case_id,
        "family_label": "clean" if label == 0 else "SD2",
        "generator_subtype": "original" if label == 0 else "sd2",
        "mask_type": "none" if label == 0 else "bbox",
        "sample_type": sample_type,
        "label": label,
        "score": 0.5,
        "detection_probability": 0.5,
    }


if __name__ == "__main__":
    unittest.main()
