# 离线演示系统运行说明

本演示系统只依赖已经筛选出的通过案例数据集，不再扫描原始 TGIF/TGIF2，也不需要在 Web 页面实时跑模型。

## 1. 在服务器导出 604 案例数据集

```bash
cd /root/autodl-tmp/aigc-forensics-server
export PYTHONPATH=src

python scripts/export_passed_cases_dataset.py \
  --selection artifacts/screening/all_passed_cases_full.json \
  --manifest artifacts/manifests/candidates.jsonl \
  --output-dir artifacts/passed_cases_604
```

检查数量：

```bash
find artifacts/passed_cases_604/cases -mindepth 1 -maxdepth 1 -type d | wc -l
find artifacts/passed_cases_604/cases -name pipeline_result.json | wc -l
```

两个结果都应为 `604`。

压缩数据集：

```bash
tar -czf artifacts/passed_cases_604.tar.gz artifacts/passed_cases_604
```

## 2. 下载到本地后的目录结构

把源码和数据集放成下面结构：

```text
aigc-forensics-server/
├── backend/
├── frontend/
├── src/
├── scripts/
├── artifacts/
│   └── passed_cases_604/
│       ├── manifest.jsonl
│       ├── selection.json
│       └── cases/
└── docs/
```

如果下载的是压缩包，在项目根目录解压：

```bash
tar -xzf passed_cases_604.tar.gz
```

## 3. 启动后端

Linux/macOS：

```bash
cd aigc-forensics-server
python -m pip install -r backend/requirements.txt

export PYTHONPATH=backend:src
export AIGC_DEMO_DATASET=artifacts/passed_cases_604
python -m uvicorn aigc_forensics_api.main:app --host 127.0.0.1 --port 8000
```

Windows PowerShell：

```powershell
cd aigc-forensics-server
python -m pip install -r backend/requirements.txt

$env:PYTHONPATH="backend;src"
$env:AIGC_DEMO_DATASET="artifacts/passed_cases_604"
python -m uvicorn aigc_forensics_api.main:app --host 127.0.0.1 --port 8000
```

后端检查：

```bash
curl http://127.0.0.1:8000/api/stats
```

## 4. 启动前端

另开一个终端：

```bash
cd aigc-forensics-server/frontend
npm install
npm run dev -- --host 127.0.0.1
```

打开：

```text
http://127.0.0.1:5173
```

## 5. 演示内容

页面包含：

- 604 个通过门槛案例的统计总览。
- 按类别、mask 类型、case ID 或 COCO ID 筛选。
- 原图、真值 mask、NFA 热力图、Mesorch 概率 mask、Mesorch 二值 mask、定位叠加图。
- 检测置信度、定位 IoU、Pixel F1、归因置信度。
- 三阶段模型版本和缓存结果。

## 6. 注意事项

- 当前演示系统读取缓存结果，不在 Web 页面重新调用 GPU 推理。
- 评委本地只需要源码、前端依赖和 `artifacts/passed_cases_604/`。
- 如果图片接口 404，优先检查 `artifacts/passed_cases_604/cases/` 是否完整解压。
