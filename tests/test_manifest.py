import tempfile
import unittest
from pathlib import Path

from aigc_forensics.contracts import FamilyLabel
from aigc_forensics.manifest import discover_candidate_sources


class ManifestDiscoveryTests(unittest.TestCase):
    def test_discovers_sd2_firefly_and_all_flux_sp_subsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mask = root / "tgif" / "masks" / "0001_mask_bbox.png_ps_mask.png"
            mask.parent.mkdir(parents=True)
            mask.write_bytes(b"mask")
            flux_mask = root / "tgif2" / "masks-flux" / "0002_mask_segm.png_ps_mask.png"
            flux_mask.parent.mkdir(parents=True)
            flux_mask.write_bytes(b"mask")
            files = [
                root / "tgif" / "sd2-sp" / "training" / "0001_mask_bbox.png_ps_mask.png_sd2_0.png",
                root / "tgif" / "ps-sp" / "training" / "0001_mask_bbox.png_ps_0.png",
                root / "tgif2" / "flux1schnell-sp" / "training" / "0002_mask_segm.png_ps_mask.png_flux1schnell_0.png",
                root / "tgif2" / "flux1dev-sp" / "validation" / "0002_mask_segm.png_ps_mask.png_flux1dev_0.png",
                root / "tgif2" / "flux1filldev-sp" / "testing" / "0002_mask_segm.png_ps_mask.png_flux1filldev_0.png",
            ]
            for file_path in files:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_bytes(b"image")

            sources = discover_candidate_sources(root)

        labels = [(source.family_label, source.generator_subtype) for source in sources]
        self.assertIn((FamilyLabel.SD2, "sd2"), labels)
        self.assertIn((FamilyLabel.FIREFLY, "ps"), labels)
        self.assertIn((FamilyLabel.FLUX, "flux1schnell"), labels)
        self.assertIn((FamilyLabel.FLUX, "flux1dev"), labels)
        self.assertIn((FamilyLabel.FLUX, "flux1filldev"), labels)
        self.assertEqual(len(sources), 5)


if __name__ == "__main__":
    unittest.main()
