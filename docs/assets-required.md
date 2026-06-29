# 需要单独下载或生成的外部资产

本仓库只整合代码、配置、契约和 Web 骨架；数据集、模型权重、训练产物和大文件不提交到 Git。

## 数据集

| 用途 | 下载内容 | 放置路径 |
| --- | --- | --- |
| SD2 与 Firefly 候选案例 | TGIF 下载包中的 `masks`、`original`、`sd2-sp`、`ps-sp` | `data/tgif/` |
| FLUX 候选案例 | TGIF2 FLUX 下载包中的 `masks-flux`、`original-flux`、`flux1schnell-sp`、`flux1dev-sp`、`flux1filldev-sp` | `data/tgif2/` |
| 可选第一阶段 smoke baseline | BR-Gen Stuff validation subset | `data/br-gen/BRGen-Stuff-Val/` |

TGIF 下载地址来自 `repos/tgif-dataset-original/README.md`：

- TGIF: `https://cloud.ilabt.imec.be/index.php/s/xEeAzrY7ES9KA8o`
- TGIF2 FLUX: `https://cloud.ilabt.imec.be/index.php/s/KG48tLZZzifC5WE`

本项目不使用 SDXL 作为归因类别；不要把 SDXL 样本加入候选 manifest。

## Checkpoints

### 最终 `assets/` 文件结构

```text
assets/
└── checkpoints/
    ├── nfa_vit/
    │   ├── nfa_vit_full.pth
    │   ├── noiseprint.pth
    │   ├── segformer_b0.pth
    │   └── segformer_b2.pth
    │
    ├── mesorch/
    │   ├── mesorch.pth
    │   └── mit_b3.pth                 # 可选：仅重新训练 Mesorch 时需要
    │
    ├── attribution/
    │   └── mask_family_attributor.pth # 后续训练第三阶段后生成
    │
    └── timm/                          # 可选：离线 timm backbone 缓存
```

### 推理必需 / 训练可选说明

| 阶段 | 资产 | 放置路径 | 说明 |
| --- | --- | --- | --- |
| Stage 1 | Full NFA-ViT checkpoint | `assets/checkpoints/nfa_vit/nfa_vit_full.pth` | BR-Gen 的 NFA-ViT README 指向百度网盘：`https://pan.baidu.com/s/1mqmMeoTzJf0TuIy17N6PFQ`，密码 `cclp`。必须包含正式图像级分类头；当前 `detector.py` 的噪声异常逻辑不能替代它。 |
| Stage 1 | DnCNN noiseprint | `assets/checkpoints/nfa_vit/noiseprint.pth` | 同上面的 NFA-ViT 百度网盘；当前工作区也已有 `repos/NFA-ViT/noiseprint.pth`，可复制或软链接。 |
| Stage 1 | SegFormer B0 pretrained | `assets/checkpoints/nfa_vit/segformer_b0.pth` | 同上面的 NFA-ViT 百度网盘中应包含 `segformer_b0_backbone_weights.pth`。 |
| Stage 1 | SegFormer B2 pretrained | `assets/checkpoints/nfa_vit/segformer_b2.pth` | 同上面的 NFA-ViT 百度网盘中应包含 `segformer_b2_backbone_weights.pth`。 |
| Stage 2 | Mesorch formal checkpoint | `assets/checkpoints/mesorch/mesorch.pth` | Mesorch README 给出 Google Drive：`https://drive.google.com/drive/folders/1jwYv-S3HAZqzz0YxM9bJynBiPv-O9-6x?usp=sharing`，百度网盘：`https://pan.baidu.com/s/13Byzl5kFc_vZHX8SNe6gGg?pwd=meso`。目录中目标文件为 `ckpt_mesorch/mesorch-98.pth`。 |
| Stage 2 training only | SegFormer MIT-B3 pretrained | `assets/checkpoints/mesorch/mit_b3.pth` | 可选。只在重新训练 Mesorch 时需要；如果使用 `mesorch.pth` 做推理，不需要这个文件。 |
| Stage 3 | Mask-family attribution checkpoint | `assets/checkpoints/attribution/mask_family_attributor.pth` | 需要在本项目 TGIF/TGIF2 数据上训练生成，不是现成下载项。 |
| Stage 3 | timm backbone cache | `assets/checkpoints/timm/` | 离线服务器可选；联网训练时 timm 可自动下载。 |

## 验证命令

```powershell
$env:PYTHONPATH = "src"
python scripts/audit_assets.py
```

正式 Linux 服务器验收使用：

```bash
PYTHONPATH=src python scripts/audit_assets.py --strict
```
