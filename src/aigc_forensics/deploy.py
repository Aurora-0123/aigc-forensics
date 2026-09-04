from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

from aigc_forensics.assets import RequiredAsset, load_required_assets


INCLUDE_PATHS = [
    ".gitignore",
    "README.md",
    "backend",
    "config",
    "docs",
    "frontend",
    "scripts",
    "src",
    "tests",
    "repos",
    "data",
    "assets",
]

EXCLUDED_NAMES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "downloads",
    ".npm-cache",
    ".superpowers",
    ".worktrees",
}

EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
}


@dataclass(frozen=True)
class ServerUploadResult:
    package_root: Path
    zip_path: Path | None
    included_paths: list[str]
    missing_required_assets: list[RequiredAsset]


def build_server_upload(root: Path, output_dir: Path, create_zip: bool = True) -> ServerUploadResult:
    root = root.resolve()
    output_dir = output_dir.resolve()
    package_root = output_dir / "aigc-forensics-server"
    if not str(package_root).startswith(str(root)):
        raise ValueError("output directory must stay inside the project root")

    if package_root.exists():
        shutil.rmtree(package_root)
    package_root.mkdir(parents=True)

    included = []
    for relative in INCLUDE_PATHS:
        source = root / relative
        if not source.exists():
            continue
        target = package_root / relative
        if source.is_dir():
            _copy_tree(source, target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        included.append(relative)

    assets = _load_assets(root)
    missing = [
        asset
        for asset in assets
        if asset.required and asset.kind.value != "runtime" and not (root / asset.target_path).exists()
    ]
    _write_manifest(package_root, included, missing)

    zip_path = None
    if create_zip:
        zip_path = output_dir / "aigc-forensics-server.zip"
        if zip_path.exists():
            zip_path.unlink()
        _zip_directory(package_root, zip_path)

    return ServerUploadResult(
        package_root=package_root,
        zip_path=zip_path,
        included_paths=included,
        missing_required_assets=missing,
    )


def _copy_tree(source: Path, target: Path) -> None:
    def ignore(_directory: str, names: list[str]) -> set[str]:
        ignored = set()
        for name in names:
            path = Path(name)
            if name in EXCLUDED_NAMES or path.suffix in EXCLUDED_SUFFIXES:
                ignored.add(name)
        return ignored

    shutil.copytree(source, target, ignore=ignore)


def _load_assets(root: Path) -> list[RequiredAsset]:
    config_path = root / "config" / "assets.required.json"
    if not config_path.exists():
        return []
    return load_required_assets(config_path)


def _write_manifest(package_root: Path, included: list[str], missing: list[RequiredAsset]) -> None:
    lines = [
        "# Server Upload Manifest",
        "",
        "This directory is the server upload bundle for the AIGC forensics system.",
        "",
        "## Included Local Content",
        "",
    ]
    for path in included:
        lines.append(f"- `{path}`")
    lines.extend(["", "## Missing Required Assets", ""])
    if not missing:
        lines.append("- None")
    else:
        for asset in missing:
            lines.append(
                f"- `{asset.asset_id}` -> `{asset.target_path}`; source: {asset.source}"
            )
    lines.extend(
        [
            "",
            "## Server Smoke Commands",
            "",
            "```bash",
            "export PYTHONPATH=src:backend",
            "python -m unittest discover -s tests -v",
            "python scripts/audit_assets.py --strict",
            "```",
            "",
            "The strict audit must pass before real model inference or bulk screening.",
        ]
    )
    (package_root / "SERVER_UPLOAD_MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _zip_directory(source: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in source.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(source.parent))


def write_server_asset_status(root: Path, output_path: Path) -> None:
    assets = _load_assets(root)
    status = []
    for asset in assets:
        target = root / asset.target_path
        status.append(
            {
                "asset_id": asset.asset_id,
                "kind": asset.kind.value,
                "required": asset.required,
                "target_path": asset.target_path,
                "exists": target.exists(),
                "source": asset.source,
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

