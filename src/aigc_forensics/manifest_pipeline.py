from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from aigc_forensics.contracts import CaseManifestRecord


@dataclass(frozen=True)
class ManifestPipelineConfig:
    output_dir: Path
    limit: int | None = None
    start_index: int = 0
    resume: bool = False


@dataclass(frozen=True)
class ManifestPipelineSummary:
    selected: int
    succeeded: int
    skipped: int
    failed: int


CaseRunner = Callable[[CaseManifestRecord, Path], None]
ProgressCallback = Callable[[int, int, CaseManifestRecord, str], None]


def read_manifest(path: Path) -> list[CaseManifestRecord]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(CaseManifestRecord.from_dict(json.loads(line)))
    return records


def run_manifest_cases(
    records: Iterable[CaseManifestRecord],
    config: ManifestPipelineConfig,
    runner: CaseRunner,
    progress: ProgressCallback | None = None,
) -> ManifestPipelineSummary:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    failed_path = config.output_dir / "failed_cases.jsonl"
    selected_records = list(records)[config.start_index :]
    if config.limit is not None:
        selected_records = selected_records[: config.limit]

    succeeded = 0
    skipped = 0
    failed = 0
    with failed_path.open("a", encoding="utf-8") as failed_handle:
        for processed, (offset, case) in enumerate(enumerate(selected_records, start=config.start_index), start=1):
            case_output_dir = config.output_dir / f"case_{offset:04d}_{case.case_id}"
            result_path = case_output_dir / "pipeline_result.json"
            if config.resume and result_path.exists():
                skipped += 1
                if progress:
                    progress(processed, len(selected_records), case, "skipped")
                continue
            try:
                runner(case, case_output_dir)
                succeeded += 1
                if progress:
                    progress(processed, len(selected_records), case, "succeeded")
            except Exception as exc:
                failed += 1
                failed_handle.write(
                    json.dumps(
                        {
                            "index": offset,
                            "case_id": case.case_id,
                            "image_path": case.image_path,
                            "error": str(exc),
                        },
                        ensure_ascii=True,
                        sort_keys=True,
                    )
                    + "\n"
                )
                failed_handle.flush()
                if progress:
                    progress(processed, len(selected_records), case, "failed")

    return ManifestPipelineSummary(
        selected=len(selected_records),
        succeeded=succeeded,
        skipped=skipped,
        failed=failed,
    )
