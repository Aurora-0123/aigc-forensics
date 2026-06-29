from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

from aigc_forensics.manifest_pipeline import ManifestPipelineConfig, read_manifest, run_manifest_cases
from aigc_forensics.pipeline import PipelineRunner
from aigc_forensics.single_image import (
    MesorchLocalizationAdapter,
    NfaNoiseDetectionAdapter,
    build_attribution_adapter,
)


ProgressCallback = Callable[[int, int, object, str], None]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the three-stage pipeline over a manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/full_pipeline"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--mesorch-threshold", type=float, default=0.5)
    parser.add_argument(
        "--progress",
        choices=["auto", "plain", "tqdm", "none"],
        default="auto",
        help="Progress display mode. auto uses tqdm when available, plain refreshes one terminal line.",
    )
    parser.add_argument(
        "--no-force-tampered",
        action="store_true",
        help="Honor the NFA detection gate. By default batch smoke forces localization/attribution to run.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    records = read_manifest(args.manifest)
    detector = NfaNoiseDetectionAdapter(project_root, args.output_dir, force_tampered=not args.no_force_tampered)
    localizer = MesorchLocalizationAdapter(project_root, args.output_dir, args.image_size, args.mesorch_threshold)
    attributor = build_attribution_adapter(project_root)
    pipeline = PipelineRunner(
        detector=detector,
        localizer=localizer,
        attributor=attributor,
        pipeline_version="manifest-v2",
    )

    def run_case(case, case_output_dir: Path) -> None:
        case_output_dir.mkdir(parents=True, exist_ok=True)
        detector.set_output_dir(case_output_dir)
        localizer.set_output_dir(case_output_dir)
        result = pipeline.run(case)
        (case_output_dir / "pipeline_result.json").write_text(
            json.dumps(result.to_dict(), ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )

    progress, close_progress = _build_progress(args.progress)
    try:
        summary = run_manifest_cases(
            records,
            ManifestPipelineConfig(
                output_dir=args.output_dir,
                limit=args.limit,
                start_index=args.start_index,
                resume=args.resume,
            ),
            run_case,
            progress=progress,
        )
    finally:
        close_progress()
    print(
        "summary "
        f"selected={summary.selected} "
        f"succeeded={summary.succeeded} "
        f"skipped={summary.skipped} "
        f"failed={summary.failed}"
    )
    print(f"failed_cases={args.output_dir / 'failed_cases.jsonl'}")
    return 0 if summary.failed == 0 else 1


def _build_progress(mode: str) -> tuple[ProgressCallback | None, Callable[[], None]]:
    if mode == "none":
        return None, lambda: None
    if mode in {"auto", "tqdm"}:
        try:
            from tqdm import tqdm

            bar = None

            def update(current: int, total: int, case, status: str) -> None:
                nonlocal bar
                if bar is None:
                    bar = tqdm(total=total, desc="pipeline", unit="case", dynamic_ncols=True, mininterval=1.0)
                bar.update(1)

            def close() -> None:
                if bar is not None:
                    bar.close()

            return update, close
        except ImportError:
            if mode == "tqdm":
                raise SystemExit("tqdm is not installed; use --progress plain or install tqdm")

    def update_plain(current: int, total: int, case, status: str) -> None:
        sys.stderr.write(f"\rpipeline {current}/{total}")
        sys.stderr.flush()

    def close_plain() -> None:
        sys.stderr.write("\n")
        sys.stderr.flush()

    return update_plain, close_plain


if __name__ == "__main__":
    raise SystemExit(main())
