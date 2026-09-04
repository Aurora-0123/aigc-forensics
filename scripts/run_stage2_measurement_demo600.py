from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DemoDatasetSummary:
    manifest_path: Path
    total: int
    families: dict[str, int]


@dataclass(frozen=True)
class Stage2MeasurementConfig:
    manifest_path: Path
    pipeline_dir: Path
    measurement_dir: Path
    output_zip: Path
    iou_threshold: float
    f1_threshold: float
    resume: bool
    progress: str
    reuse_pipeline_results: bool
    image_size: int
    mesorch_threshold: float


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Stage-2 Mesorch measurement on the curated 600-case demo_balanced_cases dataset only."
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=Path("artifacts/demo_balanced_cases"),
        help="Curated demo dataset directory containing manifest.jsonl and cases/.",
    )
    parser.add_argument("--expected-count", type=int, default=600)
    parser.add_argument("--pipeline-dir", type=Path, default=Path("artifacts/stage2_pipeline_demo600"))
    parser.add_argument("--measurement-dir", type=Path, default=Path("artifacts/stage2_measurement_demo600"))
    parser.add_argument("--output-zip", type=Path, default=Path("artifacts/stage2_measurement_demo600_download.zip"))
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--f1-threshold", type=float, default=0.75)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--mesorch-threshold", type=float, default=0.5)
    parser.add_argument("--progress", choices=["auto", "plain", "tqdm", "none"], default="auto")
    parser.add_argument("--resume", action="store_true", help="Skip cases that already have pipeline_result.json.")
    parser.add_argument(
        "--reuse-existing-pipeline-results",
        action="store_true",
        help="Summarize existing demo case pipeline_result.json files instead of rerunning the pipeline.",
    )
    parser.add_argument(
        "--allow-missing-files",
        action="store_true",
        help="Validate manifest count and path policy without requiring every image file to exist.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing them.")
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    demo_dir = _resolve_under_root(project_root, args.demo_dir)
    summary = validate_demo_dataset(
        project_root,
        demo_dir,
        expected_count=args.expected_count,
        allow_missing_files=args.allow_missing_files,
    )
    config = Stage2MeasurementConfig(
        manifest_path=summary.manifest_path,
        pipeline_dir=_resolve_under_root(project_root, args.pipeline_dir),
        measurement_dir=_resolve_under_root(project_root, args.measurement_dir),
        output_zip=_resolve_under_root(project_root, args.output_zip),
        iou_threshold=args.iou_threshold,
        f1_threshold=args.f1_threshold,
        resume=args.resume,
        progress=args.progress,
        reuse_pipeline_results=args.reuse_existing_pipeline_results,
        image_size=args.image_size,
        mesorch_threshold=args.mesorch_threshold,
    )

    commands = build_step_commands(config)
    print(f"dataset={demo_dir}")
    print(f"manifest={summary.manifest_path}")
    print(f"records={summary.total}")
    print("families=" + json.dumps(summary.families, ensure_ascii=False, sort_keys=True))
    print("planned_commands:")
    for command in commands:
        print("  " + _quote_command(command))

    if args.dry_run:
        return 0

    env = _python_env(project_root)
    for command in commands:
        subprocess.run(command, check=True, cwd=project_root, env=env)

    _write_server_notes(config, summary, demo_dir)
    subprocess.run(
        [
            sys.executable,
            "scripts/package_stage2_results.py",
            "--input-dir",
            str(config.measurement_dir),
            "--output-zip",
            str(config.output_zip),
        ],
        check=True,
        cwd=project_root,
        env=env,
    )
    print(f"download_zip={config.output_zip}")
    print(f"download_dir={config.measurement_dir}")
    return 0


def validate_demo_dataset(
    project_root: Path,
    demo_dir: Path,
    expected_count: int,
    allow_missing_files: bool = False,
) -> DemoDatasetSummary:
    project_root = project_root.resolve()
    demo_dir = demo_dir.resolve()
    manifest_path = demo_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        raise SystemExit(f"missing demo manifest: {manifest_path}")

    records = _read_jsonl(manifest_path)
    if len(records) != expected_count:
        raise SystemExit(f"expected {expected_count} demo records, found {len(records)} in {manifest_path}")

    families: dict[str, int] = {}
    missing: list[str] = []
    bad_data_paths: list[str] = []
    for record in records:
        family = str(record.get("family_label") or "unknown")
        families[family] = families.get(family, 0) + 1
        for key in ("image_path", "ground_truth_mask_path"):
            value = str(record.get(key) or "")
            if not value:
                missing.append(f"{record.get('case_id', '<unknown>')}:{key}=<empty>")
                continue
            if _is_full_data_path(project_root, value):
                bad_data_paths.append(value)
                continue
            path = _record_path(project_root, value)
            if not allow_missing_files and not path.is_file():
                missing.append(str(path))

    if bad_data_paths:
        example = bad_data_paths[0]
        raise SystemExit(
            "manifest points at the full data directory; use artifacts/demo_balanced_cases only. "
            f"Example: {example}"
        )
    if missing:
        sample = "\n".join(missing[:10])
        raise SystemExit(f"missing files referenced by demo manifest ({len(missing)} total):\n{sample}")

    return DemoDatasetSummary(manifest_path=manifest_path, total=len(records), families=dict(sorted(families.items())))


def build_step_commands(config: Stage2MeasurementConfig) -> list[list[str]]:
    results_dir = config.manifest_path.parent if config.reuse_pipeline_results else config.pipeline_dir
    commands: list[list[str]] = []
    if not config.reuse_pipeline_results:
        command = [
            sys.executable,
            "scripts/run_manifest_pipeline.py",
            "--manifest",
            str(config.manifest_path),
            "--output-dir",
            str(config.pipeline_dir),
            "--image-size",
            str(config.image_size),
            "--mesorch-threshold",
            str(config.mesorch_threshold),
            "--progress",
            config.progress,
        ]
        if config.resume:
            command.append("--resume")
        commands.append(command)

    commands.append(
        [
            sys.executable,
            "scripts/summarize_stage2_localization.py",
            "--results-dir",
            str(results_dir),
            "--manifest",
            str(config.manifest_path),
            "--output-dir",
            str(config.measurement_dir),
            "--iou-threshold",
            str(config.iou_threshold),
            "--f1-threshold",
            str(config.f1_threshold),
        ]
    )
    return commands


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"invalid JSON at {path}:{line_number}: {exc}") from exc
    return records


def _is_full_data_path(project_root: Path, path_text: str) -> bool:
    normalized = path_text.replace("\\", "/").lstrip("./")
    if normalized == "data" or normalized.startswith("data/"):
        return True
    path = Path(path_text)
    if path.is_absolute():
        try:
            path.resolve().relative_to(project_root / "data")
            return True
        except ValueError:
            return False
    return False


def _record_path(project_root: Path, path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path.resolve()
    return (project_root / path).resolve()


def _resolve_under_root(project_root: Path, path: Path) -> Path:
    resolved = path.resolve() if path.is_absolute() else (project_root / path).resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise SystemExit(f"path must stay under project root: {path}") from exc
    return resolved


def _python_env(project_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    parts = [str(project_root / "src")]
    existing = env.get("PYTHONPATH")
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _write_server_notes(config: Stage2MeasurementConfig, summary: DemoDatasetSummary, demo_dir: Path) -> None:
    config.measurement_dir.mkdir(parents=True, exist_ok=True)
    notes = [
        "Stage-2 demo600 server measurement notes",
        "",
        f"dataset_dir: {demo_dir}",
        f"manifest: {summary.manifest_path}",
        f"sample_count: {summary.total}",
        "families: " + json.dumps(summary.families, ensure_ascii=False, sort_keys=True),
        f"iou_threshold: {config.iou_threshold}",
        f"pixel_f1_threshold: {config.f1_threshold}",
        f"mesorch_threshold: {config.mesorch_threshold}",
        f"pipeline_results_dir: {config.pipeline_dir if not config.reuse_pipeline_results else summary.manifest_path.parent}",
        "",
        "Download for local figure generation:",
        f"- {config.output_zip}",
        f"- or the full directory {config.measurement_dir}",
        "",
        "Required files inside the zip/directory:",
        "- stage2_metrics_summary.json",
        "- stage2_case_scores.csv",
        "- stage2_metrics_by_family.csv",
        "- stage2_threshold_curve.csv",
        "- stage2_distribution_by_family.csv",
        "- stage2_area_ratio_errors.csv",
        "- README_stage2_measurement.txt",
        "- SERVER_STAGE2_MEASUREMENT_STEPS.txt",
    ]
    (config.measurement_dir / "SERVER_STAGE2_MEASUREMENT_STEPS.txt").write_text(
        "\n".join(notes) + "\n",
        encoding="utf-8",
    )


def _quote_command(command: list[str]) -> str:
    return " ".join(f'"{part}"' if " " in part else part for part in command)


if __name__ == "__main__":
    raise SystemExit(main())
