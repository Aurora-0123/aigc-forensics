import json
import tempfile
import unittest
from pathlib import Path

from aigc_forensics.deploy import build_server_upload


class DeploymentPackagingTests(unittest.TestCase):
    def test_build_server_upload_copies_code_repos_and_reports_missing_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            root.mkdir()
            (root / "src").mkdir()
            (root / "src" / "app.py").write_text("print('ok')", encoding="utf-8")
            (root / "repos" / "model").mkdir(parents=True)
            (root / "repos" / "model" / "model.py").write_text("MODEL = 1", encoding="utf-8")
            (root / "data" / "downloads").mkdir(parents=True)
            (root / "data" / "downloads" / "partial.zip").write_bytes(b"zip")
            (root / "data" / "tgif" / "masks").mkdir(parents=True)
            (root / "data" / "tgif" / "masks" / "sample.png").write_bytes(b"mask")
            (root / "config").mkdir()
            (root / "config" / "assets.required.json").write_text(
                json.dumps(
                    [
                        {
                            "asset_id": "dataset.required",
                            "kind": "dataset",
                            "title": "Dataset",
                            "target_path": "data/required",
                            "required": True,
                            "source": "manual",
                            "purpose": "test",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            output = root / "dist" / "server_upload"

            result = build_server_upload(root, output, create_zip=False)

            package_root = result.package_root
            self.assertTrue((package_root / "src" / "app.py").is_file())
            self.assertTrue((package_root / "repos" / "model" / "model.py").is_file())
            self.assertTrue((package_root / "data" / "tgif" / "masks" / "sample.png").is_file())
            self.assertFalse((package_root / "data" / "downloads").exists())
            manifest = (package_root / "SERVER_UPLOAD_MANIFEST.md").read_text(encoding="utf-8")
            self.assertIn("dataset.required", manifest)
            self.assertEqual(len(result.missing_required_assets), 1)


if __name__ == "__main__":
    unittest.main()
