from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


LABEL_MAP = {
    "SD2": "sd2",
    "Firefly": "firefly",
    "FLUX": "flux",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build train/val CSV files for mask-family attribution training.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("repos/mask-family-attribution/manifests/tgif_sp"))
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_rows(args.manifest)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    split_at = max(1, int(len(rows) * (1.0 - args.val_ratio)))
    train_rows = rows[:split_at]
    val_rows = rows[split_at:]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "train.csv", train_rows)
    write_csv(args.output_dir / "val.csv", val_rows)
    print(f"train {len(train_rows)} -> {args.output_dir / 'train.csv'}")
    print(f"val {len(val_rows)} -> {args.output_dir / 'val.csv'}")
    return 0


def load_rows(manifest_path: Path) -> list[tuple[str, str, str]]:
    project_root = Path.cwd().resolve()
    rows = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        label = LABEL_MAP[str(case["family_label"])]
        image_path = _resolve(project_root, Path(case["image_path"]))
        mask_path = _resolve(project_root, Path(case["ground_truth_mask_path"]))
        if image_path.exists() and mask_path.exists():
            rows.append((str(image_path), str(mask_path), label))
    if not rows:
        raise SystemExit(f"no usable rows found in {manifest_path}")
    return rows


def _resolve(project_root: Path, path: Path) -> Path:
    return path if path.is_absolute() else (project_root / path).resolve()


def write_csv(path: Path, rows: list[tuple[str, str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "mask_path", "label"])
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
