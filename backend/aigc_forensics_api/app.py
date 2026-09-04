from __future__ import annotations

from pathlib import Path

from .demo_store import DemoDatasetStore


def create_app(dataset_root: str | Path):
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse

    store = DemoDatasetStore(Path(dataset_root))
    app = FastAPI(title="AIGC Forensics Offline Demo API")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/stats")
    def get_stats():
        return store.stats()

    @app.get("/api/cases")
    def list_cases(
        family: str | None = Query(default=None),
        sample_type: str | None = Query(default=None),
        generator_subtype: str | None = Query(default=None),
        mask_type: str | None = Query(default=None),
        q: str | None = Query(default=None),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
    ):
        return store.list_cases(family, sample_type, generator_subtype, mask_type, q, page, page_size)

    @app.get("/api/cases/{case_id}")
    def get_case(case_id: str):
        case = store.get_case(case_id)
        if case is None:
            raise HTTPException(status_code=404, detail="case not found")
        return case

    @app.get("/api/assets/{case_id}/{asset_name}")
    def get_asset(case_id: str, asset_name: str):
        try:
            path = store.resolve_asset_path(case_id, asset_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="asset not found") from exc
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"asset file missing: {path}")
        return FileResponse(path)

    @app.post("/api/cases/{case_id}/infer")
    def infer_case(case_id: str):
        case = store.get_case(case_id)
        if case is None:
            raise HTTPException(status_code=404, detail="case not found")
        return {
            "job_id": f"cached-{case_id}",
            "status": "completed",
            "message": "offline demo uses cached three-stage results",
            "result": case["pipeline_result"],
        }

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        return {"job_id": job_id, "status": "completed"}

    @app.post("/api/infer")
    def infer_custom_image():
        raise HTTPException(status_code=501, detail="custom upload inference is not enabled in offline demo mode")

    return app
