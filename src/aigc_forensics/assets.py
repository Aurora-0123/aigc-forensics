from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class AssetKind(str, Enum):
    DATASET = "dataset"
    CHECKPOINT = "checkpoint"
    REPOSITORY = "repository"
    RUNTIME = "runtime"


@dataclass(frozen=True)
class RequiredAsset:
    asset_id: str
    kind: AssetKind
    title: str
    target_path: str
    required: bool
    source: str
    purpose: str
    notes: str = ""
    sha256: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RequiredAsset":
        required_fields = ["asset_id", "kind", "title", "target_path", "required", "source", "purpose"]
        missing = [field for field in required_fields if field not in payload]
        if missing:
            raise ValueError(f"asset entry missing required fields: {', '.join(missing)}")
        return cls(
            asset_id=str(payload["asset_id"]),
            kind=AssetKind(str(payload["kind"])),
            title=str(payload["title"]),
            target_path=str(payload["target_path"]),
            required=bool(payload["required"]),
            source=str(payload["source"]),
            purpose=str(payload["purpose"]),
            notes=str(payload.get("notes", "")),
            sha256=payload.get("sha256"),
        )


def load_required_assets(path: Path) -> list[RequiredAsset]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("asset config must be a JSON array")
    return [RequiredAsset.from_dict(item) for item in payload]


def summarize_assets(assets: list[RequiredAsset]) -> dict[AssetKind, int]:
    summary = {kind: 0 for kind in AssetKind}
    for asset in assets:
        summary[asset.kind] += 1
    return summary


def missing_assets(root: Path, assets: list[RequiredAsset]) -> list[RequiredAsset]:
    return [
        asset
        for asset in assets
        if asset.required and not (root / asset.target_path).exists()
    ]

