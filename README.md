# 基于篡改区域感知的 AIGC 图像溯源系统

本仓库整合系统代码、配置、接口契约、离线工具、FastAPI 后端和 Vue 3 前端骨架。数据集、模型 checkpoint、训练产物和缓存资源需要放在仓库外置目录中，不提交到 Git。

## 代码结构

- `src/aigc_forensics/`：统一数据契约、资产清单、manifest 构建、三阶段流水线、筛选逻辑、适配器接口。
- `backend/aigc_forensics_api/`：FastAPI API 入口，提供案例分页、案例详情、推理任务和预留自定义推理接口。
- `frontend/`：Vue 3 案例库与分析页前端骨架。
- `scripts/`：资产审计、候选 manifest 构建、成功案例筛选命令。
- `config/`：外部资产清单与默认流水线阈值。
- `docs/assets-required.md`：需要单独下载或训练生成的资产列表。
- `config/repositories.lock.json`：六个研究代码仓库的固定来源和 commit；这些仓库作为本地代码依赖放在 `repos/`。

## 本地代码验证

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python -m compileall -q src backend scripts tests
python scripts/audit_assets.py
```

## 离线准备流程

1. 按 `docs/assets-required.md` 下载 TGIF/TGIF2 数据和各阶段 checkpoint。
2. 确认 `repos/` 下六个研究代码仓库与 `config/repositories.lock.json` 的 commit 一致。
3. 将资产放到 `config/assets.required.json` 中声明的路径。
4. 生成候选 manifest：

```powershell
$env:PYTHONPATH = "src"
python scripts/build_candidate_manifest.py --data-root data --output artifacts/manifests/candidates.jsonl
```

4. 在 Linux 服务器运行严格资产审计：

```bash
PYTHONPATH=src python scripts/audit_assets.py --strict
```

## 后端启动

安装后端依赖后：

```bash
pip install -r backend/requirements.txt
PYTHONPATH=src:backend AIGC_CASE_MANIFEST=artifacts/manifests/candidates.jsonl uvicorn aigc_forensics_api.main:app --reload
```

## 前端启动

```bash
cd frontend
npm install
npm run dev
```

前端默认通过 Vite 代理访问 `http://127.0.0.1:8000/api`。
