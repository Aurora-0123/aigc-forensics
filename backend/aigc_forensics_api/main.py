from __future__ import annotations

import os
from pathlib import Path

from aigc_forensics_api.app import create_app


default_dataset = Path("artifacts/demo_balanced_cases")
if not default_dataset.exists():
    default_dataset = Path("artifacts/passed_cases_604")
dataset_root = Path(os.environ.get("AIGC_DEMO_DATASET", str(default_dataset)))
app = create_app(dataset_root)
