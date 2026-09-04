import json
import tempfile
import unittest
from pathlib import Path

from aigc_forensics.audit import AuditStatus, audit_assets
from aigc_forensics.assets import load_required_assets


class AuditTests(unittest.TestCase):
    def test_optional_missing_asset_warns_instead_of_failing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "assets.json"
            config.write_text(
                json.dumps(
                    [
                        {
                            "asset_id": "required.asset",
                            "kind": "dataset",
                            "title": "Required",
                            "target_path": "missing-required",
                            "required": True,
                            "source": "manual",
                            "purpose": "test",
                        },
                        {
                            "asset_id": "optional.asset",
                            "kind": "checkpoint",
                            "title": "Optional",
                            "target_path": "missing-optional",
                            "required": False,
                            "source": "manual",
                            "purpose": "test",
                        },
                    ]
                ),
                encoding="utf-8",
            )

            checks = audit_assets(root, load_required_assets(config))

        by_subject = {check.subject: check.status for check in checks}
        self.assertEqual(by_subject["required.asset"], AuditStatus.FAIL)
        self.assertEqual(by_subject["optional.asset"], AuditStatus.WARN)


if __name__ == "__main__":
    unittest.main()
