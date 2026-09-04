from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


DEFAULT_PATTERNS = [
    "*.json",
    "*.csv",
    "*.txt",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Package Stage-2 measurement outputs for local download.")
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/stage2_measurement_demo600"))
    parser.add_argument("--output-zip", type=Path, default=Path("artifacts/stage2_measurement_demo600_download.zip"))
    args = parser.parse_args()

    if not args.input_dir.exists():
        raise SystemExit(f"input directory does not exist: {args.input_dir}")

    files = _collect_files(args.input_dir)
    if not files:
        raise SystemExit(f"no measurement files found in {args.input_dir}")

    manifest_path = args.input_dir / "DOWNLOAD_FILES.txt"
    manifest_path.write_text(
        "\n".join(str(path.relative_to(args.input_dir)) for path in files) + "\n",
        encoding="utf-8",
    )
    files = _collect_files(args.input_dir)

    args.output_zip.parent.mkdir(parents=True, exist_ok=True)
    if args.output_zip.exists():
        args.output_zip.unlink()
    with zipfile.ZipFile(args.output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in files:
            archive.write(file_path, file_path.relative_to(args.input_dir.parent))

    print(f"packaged_files={len(files)}")
    print(f"zip={args.output_zip}")
    print(f"manifest={manifest_path}")
    return 0


def _collect_files(input_dir: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in DEFAULT_PATTERNS:
        files.extend(path for path in input_dir.glob(pattern) if path.is_file())
    return sorted(set(files))


if __name__ == "__main__":
    raise SystemExit(main())
