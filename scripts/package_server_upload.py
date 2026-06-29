from __future__ import annotations

import argparse
from pathlib import Path

from aigc_forensics.deploy import build_server_upload, write_server_asset_status


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a self-contained server upload bundle.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("dist/server_upload"))
    parser.add_argument("--no-zip", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    result = build_server_upload(root, output_dir, create_zip=not args.no_zip)
    write_server_asset_status(root, output_dir / "server_asset_status.json")

    print(f"Package directory: {result.package_root}")
    if result.zip_path:
        print(f"Package zip: {result.zip_path}")
    print(f"Included roots: {', '.join(result.included_paths)}")
    print(f"Missing required assets: {len(result.missing_required_assets)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

