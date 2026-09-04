import json
import tempfile
import unittest
from pathlib import Path

from aigc_forensics.assets import AssetKind, load_required_assets, summarize_assets


class RequiredAssetsTests(unittest.TestCase):
    def test_required_assets_config_lists_external_datasets_and_checkpoints(self):
        assets = load_required_assets(Path("config/assets.required.json"))
        ids = {asset.asset_id for asset in assets}

        self.assertIn("dataset.tgif.sd2_sp", ids)
        self.assertIn("dataset.tgif.firefly_ps_sp", ids)
        self.assertIn("dataset.tgif2.flux1schnell_sp", ids)
        self.assertIn("dataset.tgif2.flux1dev_sp", ids)
        self.assertIn("dataset.tgif2.flux1filldev_sp", ids)
        self.assertIn("checkpoint.nfa_vit.full", ids)
        self.assertIn("checkpoint.mesorch.full", ids)
        self.assertIn("checkpoint.attribution.trained", ids)

    def test_asset_loader_rejects_missing_required_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "assets.json"
            path.write_text(json.dumps([{"asset_id": "broken"}]), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_required_assets(path)

    def test_asset_summary_groups_by_kind(self):
        assets = load_required_assets(Path("config/assets.required.json"))

        summary = summarize_assets(assets)

        self.assertGreaterEqual(summary[AssetKind.DATASET], 7)
        self.assertGreaterEqual(summary[AssetKind.CHECKPOINT], 3)


if __name__ == "__main__":
    unittest.main()
