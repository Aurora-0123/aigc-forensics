# 服务器部署与单图/批量测试说明

## 1. 顶层目录

把上传包解压后，服务器建议整理成下面结构：

```text
aigc-forensics-server/
├── assets/
│   └── checkpoints/
│       ├── nfa-vit/
│       │   ├── checkpoint-9999.pth
│       │   ├── noiseprint.pth
│       │   ├── segformer_b0_backbone_weights.pth
│       │   └── segformer_b2_backbone_weights.pth
│       ├── mesorch/
│       │   └── mesorch-98.pth
│       ├── attribution/
│       │   └── mask_family_attributor.pth
│       └── timm/
├── data/
│   ├── tgif/
│   │   ├── masks/
│   │   ├── original/
│   │   ├── sd2-sp/
│   │   └── ps-sp/
│   └── tgif2/
│       ├── masks-flux/
│       ├── original-flux/
│       ├── flux1schnell-sp/
│       ├── flux1dev-sp/
│       └── flux1filldev-sp/
├── repos/
├── scripts/
├── src/
├── backend/
├── frontend/
└── config/
```

`data/downloads/` 只是本地下载缓存目录，不应放入服务器正式运行目录。

## 2. 服务器环境

推荐：

```bash
conda create -n aigc-forensics python=3.10 -y
conda activate aigc-forensics
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install imdlbenco timm albumentations opencv-python pillow numpy tensorboard fastapi "uvicorn[standard]"
```

如果服务器 CUDA/PyTorch 版本已有统一要求，以服务器可用 CUDA 版 PyTorch 为准。

## 3. 资产审计

```bash
export PYTHONPATH=src
python scripts/audit_assets.py --strict
```

如果 `assets/checkpoints/attribution/mask_family_attributor.pth` 还没有训练出来，严格审计会失败。这不影响当前 smoke fallback 单图跑通，但会影响正式第三阶段归因。

## 4. 生成 Mesorch 测试 JSON

全流程当前只走各模块测试/推理路径，因此所有数据统一放入 Mesorch test 数据集：

```bash
export PYTHONPATH=src
python scripts/build_mesorch_test_json.py \
  --data-root data \
  --output-dir artifacts/mesorch \
  --dataset-name aigc_all
```

输出：

```text
artifacts/mesorch/mesorch_test_all.json
artifacts/mesorch/test_datasets.json
artifacts/mesorch/mesorch_missing_masks.txt
```

如果 `mesorch_missing_masks.txt` 非空，先检查 mask 是否放错目录。

## 5. 生成候选案例 manifest

```bash
export PYTHONPATH=src
python scripts/build_candidate_manifest.py \
  --data-root data \
  --output artifacts/manifests/candidates.jsonl
```

## 6. 单图全流程 smoke

先从 `artifacts/manifests/candidates.jsonl` 里挑一条样本，或者直接指定一张图和对应 mask：

```bash
export PYTHONPATH=src
python scripts/run_single_image_pipeline.py \
  --image data/tgif/sd2-sp/testing/你的图片.png \
  --mask data/tgif/masks/对应mask.png \
  --family-label SD2 \
  --generator-subtype sd2 \
  --output-dir artifacts/single_image_pipeline
```

输出：

```text
artifacts/single_image_pipeline/pipeline_result.json
artifacts/single_image_pipeline/stage1_nfa_heatmap.png
artifacts/single_image_pipeline/stage2_mesorch_probability_mask.png
artifacts/single_image_pipeline/stage2_mesorch_binary_mask.png
artifacts/single_image_pipeline/stage2_mesorch_overlay.png
```

注意：当前单图脚本中 Stage 1 和 Stage 2 会真实跑；如果归因 checkpoint 尚未训练，Stage 3 使用 `smoke-attribution-fallback`，只用于验证全流程接口和文件流转。

## 7. 大批量测试前检查

大批量前至少确认：

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -v
python -m compileall -q src backend scripts tests
python scripts/audit_assets.py
```

## 8. 批量常驻模型推理

单图和 100 张 smoke 通过后，不要继续用 `run_single_image_pipeline.py` 跑全量；该脚本每张图都会重新加载模型。

使用 manifest 批量入口：

```bash
export PYTHONPATH=src
python scripts/run_manifest_pipeline.py \
  --manifest artifacts/manifests/candidates.jsonl \
  --output-dir artifacts/full_pipeline_500 \
  --limit 500 \
  --resume
```

检查：

```bash
find artifacts/full_pipeline_500 -name pipeline_result.json | wc -l
cat artifacts/full_pipeline_500/failed_cases.jsonl
```

如果 500 张稳定，再跑全量：

```bash
export PYTHONPATH=src
python scripts/run_manifest_pipeline.py \
  --manifest artifacts/manifests/candidates.jsonl \
  --output-dir artifacts/full_pipeline \
  --resume
```

断点续跑：

```bash
python scripts/run_manifest_pipeline.py \
  --manifest artifacts/manifests/candidates.jsonl \
  --output-dir artifacts/full_pipeline \
  --start-index 20000 \
  --resume
```

当前 Stage 3 若仍显示 `smoke-attribution-fallback`，表示第三阶段还不是正式归因结论；筛选仍可先基于 NFA 与 Mesorch 指标推进。

## 9. 案例筛选

批量结果稳定后，从 `artifacts/full_pipeline/**/pipeline_result.json` 中筛选表现最好的 300 份：

```bash
export PYTHONPATH=src
python scripts/screen_cases.py \
  --results-dir artifacts/full_pipeline \
  --manifest artifacts/manifests/candidates.jsonl \
  --output-json artifacts/screening/top300_cases.json \
  --limit 300 \
  --mode top
```

输出文件：

```text
artifacts/screening/top300_cases.json
```

筛选门槛仍使用默认四项：

```text
detection_probability >= 0.80
localization_iou >= 0.60
localization_pixel_f1 >= 0.75
attribution_confidence >= 0.70
predicted_family == family_label
```

如果当前第三阶段仍是 fallback，则 `predicted_family` 会等于 manifest 标签，`attribution_confidence` 为 1.0；此时 Top 300 主要由 NFA 与 Mesorch 指标决定。
