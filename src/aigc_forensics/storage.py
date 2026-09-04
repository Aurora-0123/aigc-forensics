from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from aigc_forensics.contracts import CaseManifestRecord, FamilyLabel


@dataclass(frozen=True)
class CasePage:
    items: list[CaseManifestRecord]
    total: int
    page: int
    page_size: int


class CaseStore:
    def __init__(self, cases: list[CaseManifestRecord]):
        self._cases = {case.case_id: case for case in cases}

    @classmethod
    def from_jsonl(cls, path: Path) -> "CaseStore":
        cases = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cases.append(CaseManifestRecord.from_dict(json.loads(line)))
        return cls(cases)

    def get(self, case_id: str) -> CaseManifestRecord | None:
        return self._cases.get(case_id)

    def list_cases(
        self,
        family: FamilyLabel | None = None,
        generator_subtype: str | None = None,
        mask_type: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> CasePage:
        items = list(self._cases.values())
        if family is not None:
            items = [case for case in items if case.family_label == family]
        if generator_subtype:
            items = [case for case in items if case.generator_subtype == generator_subtype]
        if mask_type:
            items = [case for case in items if case.mask_type == mask_type]
        items.sort(key=lambda case: case.case_id)
        total = len(items)
        start = max(page - 1, 0) * page_size
        return CasePage(items=items[start : start + page_size], total=total, page=page, page_size=page_size)

