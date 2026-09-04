from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from aigc_forensics.contracts import CaseManifestRecord, FamilyLabel


@dataclass(frozen=True)
class CandidateSource:
    image_path: Path
    mask_path: Path
    family_label: FamilyLabel
    generator_subtype: str
    split: str
    mask_type: str
    generation_variant: str
    source_coco_id: str


SUBSETS = {
    ("tgif", "sd2-sp"): (FamilyLabel.SD2, "sd2"),
    ("tgif", "ps-sp"): (FamilyLabel.FIREFLY, "ps"),
    ("tgif2", "flux1schnell-sp"): (FamilyLabel.FLUX, "flux1schnell"),
    ("tgif2", "flux1dev-sp"): (FamilyLabel.FLUX, "flux1dev"),
    ("tgif2", "flux1filldev-sp"): (FamilyLabel.FLUX, "flux1filldev"),
}


def discover_candidate_sources(data_root: Path) -> list[CandidateSource]:
    masks = _build_mask_index(data_root)
    sources: list[CandidateSource] = []
    for (dataset_dir, subset), (family, subtype) in SUBSETS.items():
        subset_root = data_root / dataset_dir / subset
        if not subset_root.exists():
            continue
        for image_path in subset_root.rglob("*.png"):
            parsed = _parse_image_name(image_path.name, family)
            if parsed is None:
                continue
            mask_path = masks.get(parsed["mask_key"])
            if mask_path is None:
                continue
            sources.append(
                CandidateSource(
                    image_path=image_path,
                    mask_path=mask_path,
                    family_label=family,
                    generator_subtype=subtype,
                    split=image_path.parent.name,
                    mask_type=parsed["mask_type"],
                    generation_variant=parsed["variant"],
                    source_coco_id=parsed["source_coco_id"],
                )
            )
    sources.sort(key=lambda source: str(source.image_path))
    return sources


def build_case_manifest(
    data_root: Path,
    path_resolver: Callable[[Path], str] | None = None,
) -> list[CaseManifestRecord]:
    resolver = path_resolver or (lambda path: str(path))
    records = []
    for source in discover_candidate_sources(data_root):
        width, height = _image_size(source.image_path)
        records.append(
            CaseManifestRecord(
                case_id=_case_id(source),
                source_coco_id=source.source_coco_id,
                split=source.split,
                image_path=resolver(source.image_path),
                ground_truth_mask_path=resolver(source.mask_path),
                family_label=source.family_label,
                generator_subtype=source.generator_subtype,
                mask_type=source.mask_type,
                generation_variant=source.generation_variant,
                image_width=width,
                image_height=height,
                ground_truth_area_ratio=0.0,
                image_sha256=_sha256(source.image_path),
                mask_sha256=_sha256(source.mask_path),
            )
        )
    return records


def write_jsonl_manifest(records: list[CaseManifestRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) for record in records]
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _build_mask_index(data_root: Path) -> dict[str, Path]:
    index = {}
    for mask_root in [
        data_root / "tgif" / "masks",
        data_root / "tgif2" / "masks-flux",
        data_root / "tgif2" / "masks",
    ]:
        if mask_root.exists():
            for path in mask_root.rglob("*.png"):
                index[path.name] = path
    return index


def _parse_image_name(name: str, family: FamilyLabel) -> dict[str, str] | None:
    if family == FamilyLabel.FIREFLY:
        match = re.match(r"^(?P<coco>.+?)_mask_(?P<mask_type>bbox|segm|random)\.png_ps_(?P<variant>\d+)\.png$", name)
        if not match:
            return None
        return {
            "source_coco_id": match.group("coco"),
            "mask_type": match.group("mask_type"),
            "variant": match.group("variant"),
            "mask_key": f"{match.group('coco')}_mask_{match.group('mask_type')}.png_ps_mask.png",
        }
    match = re.match(
        r"^(?P<coco>.+?)_mask_(?P<mask_type>bbox|segm|random)\.png_ps_mask\.png_.+?_(?P<variant>\d+)\.png$",
        name,
    )
    if not match:
        return None
    return {
        "source_coco_id": match.group("coco"),
        "mask_type": match.group("mask_type"),
        "variant": match.group("variant"),
        "mask_key": f"{match.group('coco')}_mask_{match.group('mask_type')}.png_ps_mask.png",
    }


def _case_id(source: CandidateSource) -> str:
    raw = f"{source.family_label.value}:{source.generator_subtype}:{source.image_path.as_posix()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as image:
            return image.size
    except Exception:
        return (0, 0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/manifests/candidates.jsonl"))
    args = parser.parse_args()

    records = build_case_manifest(args.data_root)
    write_jsonl_manifest(records, args.output)
    print(f"wrote {len(records)} candidate records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

