from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

SPLIT_MAP = {
    "training": "train",
    "validation": "val",
}

# 只做最小可跑版
SUBSET_TO_LABEL = {
    "sd2-sp": "sd2",
    "ps-sp": "firefly",
    "flux1schnell-sp": "flux",
}

MASK_DIRS = ["masks", "masks-flux"]


def build_mask_index(root: Path) -> dict[str, Path]:
    index = {}
    for mask_dir in MASK_DIRS:
        mask_root = root / mask_dir
        if not mask_root.exists():
            continue
        for p in mask_root.rglob("*.png"):
            index[p.name] = p
    return index


def find_mask_for_sd2_or_flux(fake_name: str, mask_index: dict[str, Path]) -> Path | None:
    # 例如:
    # 123_mask_bbox.png_ps_mask.png_sd2_0.png
    # 123_mask_bbox.png_ps_mask.png_flux1schnell_0.png
    m = re.match(r"^(.*?_mask_(?:bbox|segm|random)\.png_ps_mask\.png)_.+?_\d+\.png$", fake_name)
    if not m:
        return None
    key = m.group(1)
    return mask_index.get(key)


def find_mask_for_ps(fake_name: str, mask_index: dict[str, Path]) -> Path | None:
    # 例如:
    # 123_mask_bbox.png_ps_0.png
    # 对应 mask 在 masks 目录里是:
    # 123_mask_bbox.png_ps_mask.png
    m = re.match(r"^(.*?_mask_(?:bbox|segm|random)\.png)_ps_\d+\.png$", fake_name)
    if not m:
        return None
    key = m.group(1) + "_ps_mask.png"
    return mask_index.get(key)


def find_mask(fake_path: Path, label: str, mask_index: dict[str, Path]) -> Path | None:
    fake_name = fake_path.name
    if label == "firefly":
        return find_mask_for_ps(fake_name, mask_index)
    return find_mask_for_sd2_or_flux(fake_name, mask_index)


def collect_rows(root: Path, split_name: str) -> list[tuple[str, str, str]]:
    rows = []
    mask_index = build_mask_index(root)

    for subset_name, label in SUBSET_TO_LABEL.items():
        subset_dir = root / subset_name / split_name
        if not subset_dir.exists():
            print(f"[warn] missing subset: {subset_dir}")
            continue

        for img_path in subset_dir.rglob("*.png"):
            mask_path = find_mask(img_path, label, mask_index)
            if mask_path is None:
                print(f"[warn] no mask matched: {img_path.name}")
                continue
            rows.append((str(img_path.resolve()), str(mask_path.resolve()), label))

    return rows


def write_csv(rows: list[tuple[str, str, str]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "mask_path", "label"])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="TGIF 根目录")
    parser.add_argument("--output_dir", required=True, help="输出 CSV 目录")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    root = Path(args.root)
    out_dir = Path(args.output_dir)

    for raw_split, out_split in SPLIT_MAP.items():
        rows = collect_rows(root, raw_split)
        random.shuffle(rows)
        out_csv = out_dir / f"{out_split}.csv"
        write_csv(rows, out_csv)
        print(f"[ok] {out_split}: {len(rows)} samples -> {out_csv}")


if __name__ == "__main__":
    main()