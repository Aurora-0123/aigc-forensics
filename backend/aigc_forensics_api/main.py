from __future__ import annotations

import os
from pathlib import Path

from aigc_forensics_api.app import create_app


def _default_dataset_root() -> Path:
    explicit = os.environ.get("AIGC_DEMO_DATASET")
    if explicit:
        return Path(explicit)
    for candidate in [
        Path("artifacts/web_demo_cases"),
        Path("artifacts/demo_balanced_cases"),
        Path("artifacts/passed_cases_604"),
    ]:
        if candidate.exists():
            return candidate
    return Path("artifacts/passed_cases_604")


dataset_root = _default_dataset_root()
app = create_app(dataset_root)
