from __future__ import annotations

import argparse
from pathlib import Path

from aigc_forensics.contracts import FamilyLabel
from aigc_forensics.single_image import SingleImageRunConfig, run_single_image_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the three-stage pipeline on one image for smoke testing.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--family-label", choices=[label.value for label in FamilyLabel], default=FamilyLabel.SD2.value)
    parser.add_argument("--generator-subtype", default="sd2")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/single_image_pipeline"))
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--mesorch-threshold", type=float, default=0.5)
    parser.add_argument(
        "--no-force-tampered",
        action="store_true",
        help="Honor the NFA detection gate. By default smoke testing forces stage 2/3 to run.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    result = run_single_image_pipeline(
        SingleImageRunConfig(
            project_root=project_root,
            image_path=args.image,
            mask_path=args.mask,
            output_dir=args.output_dir,
            family_label=FamilyLabel(args.family_label),
            generator_subtype=args.generator_subtype,
            image_size=args.image_size,
            force_tampered=not args.no_force_tampered,
            mesorch_threshold=args.mesorch_threshold,
        )
    )
    print(f"status={result.status}")
    print(f"result={args.output_dir / 'pipeline_result.json'}")
    if result.localization:
        print(f"mesorch_binary_mask={result.localization.binary_mask_path}")
    if result.attribution:
        print(f"attribution_model={result.attribution.model_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
