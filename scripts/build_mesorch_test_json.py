from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


SUBSETS = [
    ("tgif", "sd2-sp"),
    ("tgif", "ps-sp"),
    ("tgif2", "flux1schnell-sp"),
    ("tgif2", "flux1dev-sp"),
    ("tgif2", "flux1filldev-sp"),
]

MASK_DIRS = [
    ("tgif", "masks"),
    ("tgif2", "masks-flux"),
    ("tgif2", "masks"),
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Mesorch JsonDataset test files from TGIF/TGIF2 folders."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/mesorch"))
    parser.add_argument("--dataset-name", default="aigc_all")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    mask_index = build_mask_index(data_root)
    pairs, missing_masks = build_pairs(data_root, mask_index)

    samples_json = output_dir / "mesorch_test_all.json"
    samples_json.write_text(json.dumps(pairs, indent=2), encoding="utf-8")

    test_datasets_json = output_dir / "test_datasets.json"
    test_datasets_json.write_text(
        json.dumps({args.dataset_name: str(samples_json)}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    missing_report = output_dir / "mesorch_missing_masks.txt"
    missing_report.write_text("\n".join(missing_masks) + ("\n" if missing_masks else ""), encoding="utf-8")

    print(f"data root: {data_root}")
    print(f"matched samples: {len(pairs)}")
    print(f"missing masks: {len(missing_masks)}")
    print(f"samples json: {samples_json}")
    print(f"test datasets json: {test_datasets_json}")
    print(f"missing report: {missing_report}")
    return 0


def build_mask_index(data_root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for dataset, mask_dir in MASK_DIRS:
        root = data_root / dataset / mask_dir
        if not root.exists():
            continue
        for path in root.rglob("*.png"):
            index[path.name] = path.resolve()
    return index


def build_pairs(data_root: Path, mask_index: dict[str, Path]) -> tuple[list[list[str]], list[str]]:
    pairs: list[list[str]] = []
    missing_masks: list[str] = []

    for dataset, subset in SUBSETS:
        subset_root = data_root / dataset / subset
        if not subset_root.exists():
            continue

        for image_path in sorted(subset_root.rglob("*.png")):
            mask_name = expected_mask_name(image_path.name, subset)
            if mask_name is None:
                continue

            mask_path = mask_index.get(mask_name)
            if mask_path is None:
                missing_masks.append(f"{image_path.resolve()}\tmissing {mask_name}")
                continue

            pairs.append([str(image_path.resolve()), str(mask_path)])

    return pairs, missing_masks


def expected_mask_name(image_name: str, subset: str) -> str | None:
    if subset == "ps-sp":
        match = re.match(r"^(?P<coco>.+?)_mask_(?P<mask_type>bbox|segm|random)\.png_ps_(?P<variant>\d+)\.png$", image_name)
        if match is None:
            return None
        return f"{match.group('coco')}_mask_{match.group('mask_type')}.png_ps_mask.png"

    match = re.match(
        r"^(?P<coco>.+?)_mask_(?P<mask_type>bbox|segm|random)\.png_ps_mask\.png_.+?_(?P<variant>\d+)\.png$",
        image_name,
    )
    if match is None:
        return None
    return f"{match.group('coco')}_mask_{match.group('mask_type')}.png_ps_mask.png"


if __name__ == "__main__":
    raise SystemExit(main())
