# AIGC Image Forensics Pipeline

This repository contains a three-stage AIGC image forensics system:

1. **Tampering detection** with NFA-ViT / noiseprint analysis.
2. **Tampering localization** with Mesorch.
3. **Generator family attribution** with a mask-guided attribution model.

The repository keeps source code, adapters, scripts, configs, tests, and the referenced research code under `repos/`. Large datasets, checkpoints, full inference caches, and demo case packs are intentionally excluded from Git.

## Repository Layout

```text
backend/                    FastAPI demo/API backend
frontend/                   Vue 3 demo frontend
src/aigc_forensics/         unified contracts, pipeline, adapters, screening code
scripts/                    asset audit, manifest building, inference, screening, export tools
config/                     required assets and locked repository metadata
repos/                      referenced research implementations
tests/                      unit tests for contracts, manifests, screening, batch runner
assets/                     user-provided checkpoints, not committed
data/                       user-provided datasets, not committed
artifacts/                  generated manifests/results, not committed
```

## Runtime Recommendation

Official full inference was prepared for:

```text
Linux
Python 3.10 or 3.12
CUDA-capable GPU, recommended 24-32 GB VRAM
16+ CPU cores
```

Install base dependencies:

```bash
python -m pip install -r requirements.full.txt
```

For CUDA PyTorch, install the wheel matching your server CUDA version from the official PyTorch instructions before running full inference.

## Required Datasets

Place datasets under `data/` with this structure:

```text
data/
├── tgif/
│   ├── original/
│   ├── masks/
│   ├── sd2-sp/
│   └── ps-sp/
└── tgif2/
    ├── original-flux/
    ├── masks-flux/
    ├── flux1schnell-sp/
    ├── flux1dev-sp/
    └── flux1filldev-sp/
```

Download sources recorded in `config/assets.required.json`:

| Asset | Target path | Source |
| --- | --- | --- |
| TGIF original / masks / SD2-sp / PS-sp | `data/tgif/...` | `https://cloud.ilabt.imec.be/index.php/s/xEeAzrY7ES9KA8o` |
| TGIF2 FLUX original / masks / FLUX-sp subsets | `data/tgif2/...` | `https://cloud.ilabt.imec.be/index.php/s/KG48tLZZzifC5WE` |

Optional BR-Gen validation data for original NFA-ViT reproduction:

```text
data/br-gen/BRGen-Stuff-Val
source: https://pan.baidu.com/s/180LOvt-xMkTwU5mTsCYCew
password: cclp
```

For this project pipeline, TGIF and TGIF2 FLUX subsets are the important datasets. `TGIF2-random` is not required for the curated three-stage screening flow.

## Required Checkpoints

Create this structure:

```text
assets/
└── checkpoints/
    ├── nfa-vit/
    │   ├── checkpoint-9999.pth
    │   ├── noiseprint.pth
    │   ├── segformer_b0_backbone_weights.pth
    │   └── segformer_b2_backbone_weights.pth
    ├── mesorch/
    │   └── mesorch-98.pth
    └── attribution/
        └── mask_family_attributor.pth
```

Download / creation sources:

| Checkpoint | Target path | Source / notes |
| --- | --- | --- |
| NFA-ViT full checkpoint | `assets/checkpoints/nfa-vit/checkpoint-9999.pth` | Baidu Netdisk `https://pan.baidu.com/s/1mqmMeoTzJf0TuIy17N6PFQ`, password `cclp` |
| NFA-ViT noiseprint | `assets/checkpoints/nfa-vit/noiseprint.pth` | Same Baidu Netdisk, password `cclp` |
| NFA-ViT SegFormer B0 | `assets/checkpoints/nfa-vit/segformer_b0_backbone_weights.pth` | Same Baidu Netdisk, password `cclp` |
| NFA-ViT SegFormer B2 | `assets/checkpoints/nfa-vit/segformer_b2_backbone_weights.pth` | Same Baidu Netdisk, password `cclp` |
| Mesorch checkpoint | `assets/checkpoints/mesorch/mesorch-98.pth` | Google Drive `https://drive.google.com/drive/folders/1jwYv-S3HAZqzz0YxM9bJynBiPv-O9-6x?usp=sharing`; Baidu `https://pan.baidu.com/s/13Byzl5kFc_vZHX8SNe6gGg?pwd=meso` |
| Attribution checkpoint | `assets/checkpoints/attribution/mask_family_attributor.pth` | Train with `repos/mask-family-attribution` after generating attribution CSVs |

Optional for Mesorch retraining only:

```text
assets/checkpoints/mesorch/mit_b3.pth
source: NVlabs SegFormer repository
```

Mesorch inference with `mesorch-98.pth` does not require `mit_b3.pth`.

## Basic Full Pipeline Flow

From repository root:

```bash
export PYTHONPATH=src

python scripts/audit_assets.py --strict

python scripts/build_mesorch_test_json.py \
  --data-root data \
  --output-dir artifacts/mesorch \
  --dataset-name aigc_all

python scripts/build_candidate_manifest.py \
  --data-root data \
  --output artifacts/manifests/candidates.jsonl
```

Run one image through all three stages:

```bash
python scripts/run_single_image_pipeline.py \
  --image data/tgif/ps-sp/training/apple/110999_mask_bbox.png_ps_0.png \
  --mask data/tgif/masks/training/spoon/110999_mask_bbox.png_ps_mask.png \
  --family-label Firefly \
  --generator-subtype ps \
  --output-dir artifacts/single_image_pipeline
```

Run full manifest inference:

```bash
python scripts/run_manifest_pipeline.py \
  --manifest artifacts/manifests/candidates.jsonl \
  --output-dir artifacts/full_pipeline_formal_attr \
  --resume \
  --progress tqdm
```

Screen all passing cases:

```bash
python scripts/screen_cases.py \
  --results-dir artifacts/full_pipeline_formal_attr \
  --manifest artifacts/manifests/candidates.jsonl \
  --output-json artifacts/screening/all_passed_cases_full.json \
  --limit 100000 \
  --mode top
```

Export a balanced offline demo dataset:

```bash
python scripts/export_balanced_demo_dataset.py \
  --results-dir artifacts/full_pipeline_formal_attr \
  --manifest artifacts/manifests/candidates.jsonl \
  --output-dir artifacts/demo_balanced_cases \
  --per-family 200
```

## Attribution Checkpoint Training

Build CSVs:

```bash
python scripts/build_attribution_csv.py \
  --manifest artifacts/manifests/candidates.jsonl \
  --output-dir repos/mask-family-attribution/manifests/tgif_sp \
  --val-ratio 0.15
```

Train inside the attribution repo:

```bash
cd repos/mask-family-attribution
PYTHONPATH=. python -m src.train --config configs/final_attribution.yaml
```

Copy the trained checkpoint:

```bash
mkdir -p ../../assets/checkpoints/attribution
cp outputs/fast_attribution/best.pt ../../assets/checkpoints/attribution/mask_family_attributor.pth
```

If the server cannot access HuggingFace, use a mirror:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## Offline Demo

The backend can read a generated demo dataset:

```bash
export PYTHONPATH=backend:src
export AIGC_DEMO_DATASET=artifacts/demo_balanced_cases
python -m uvicorn aigc_forensics_api.main:app --host 127.0.0.1 --port 8000
```

Frontend:

```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open:

```text
http://127.0.0.1:5173
```

## What Is Not Included

The following are intentionally excluded and must not be committed:

- `data/`
- `assets/checkpoints/`
- `artifacts/full_pipeline_*`
- `artifacts/demo_balanced_cases`
- `artifacts/passed_cases_604`
- `frontend/node_modules/`
- Python virtual environments
- zip/tar archives

See `config/assets.required.json` for the canonical asset list and target paths.
