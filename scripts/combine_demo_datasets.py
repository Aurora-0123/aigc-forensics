from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def combine_demo_datasets(dataset_roots: list[Path], output_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for root in dataset_roots:
        manifest = root / "manifest.jsonl"
        if not manifest.exists():
            raise FileNotFoundError(f"manifest not found: {manifest}")
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row.setdefault("sample_type", "positive")
            row.setdefault("label", 0 if row.get("sample_type") == "negative" else 1)
            rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    normalized = []
    for rank, row in enumerate(rows, start=1):
        item = dict(row)
        item["rank"] = rank
        normalized.append(item)

    (output_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in normalized)
        + ("\n" if normalized else ""),
        encoding="utf-8",
    )
    sample_types = Counter(str(row.get("sample_type", "positive")) for row in normalized)
    families = Counter(str(row.get("family_label", "unknown")) for row in normalized)
    summary = {
        "dataset_type": "combined_web_demo_cases",
        "sources": [str(root) for root in dataset_roots],
        "total": len(normalized),
        "sample_types": dict(sorted(sample_types.items())),
        "families": dict(sorted(families.items())),
    }
    (output_dir / "selection.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Combine positive and negative demo manifests for the web demo.")
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/web_demo_cases"))
    args = parser.parse_args()

    summary = combine_demo_datasets(args.dataset, args.output_dir)
    print(f"total={summary['total']}")
    print(f"sample_types={summary['sample_types']}")
    print(f"output_dir={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
