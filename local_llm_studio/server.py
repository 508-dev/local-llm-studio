from __future__ import annotations

import hashlib
import io
import json
import logging
import random
import sys
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from . import __version__
from .auth import (
    SESSION_COOKIE_NAME,
    is_request_authenticated,
    make_session_cookie_value,
    render_login_html,
    verify_token,
)
from .config import Settings, settings
from .downloads import DownloadManager, get_model_cache_bytes
from .gpu import get_disk_status, get_gpu_status
from .llm_servers import get_llm_servers_status, unload_llm_server
from .models.registry import build_registry, get_adapter, list_adapters
from .storage import (
    delete_gallery_item,
    ensure_outputs_dir,
    list_gallery,
    resolve_output_file,
)
from .worker import GPUWorker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("local_llm_studio.server")

_AUTH_EXEMPT_PATHS = {"/login", "/auth/login", "/auth/logout", "/static/style.css"}


class UnloadLLMRequest(BaseModel):
    server_id: str
    model: str | None = None


def create_app(cfg: Settings | None = None) -> FastAPI:
    active_cfg = cfg or settings
    registry = build_registry(active_cfg)
    downloads = DownloadManager(active_cfg)
    worker = GPUWorker(cfg=active_cfg, registry=registry)

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        ensure_outputs_dir(active_cfg)
        if not active_cfg.is_loopback_host() and not active_cfg.auth_token:
            logger.warning(
                "SECURITY WARNING: Binding to non-loopback address %s:%s WITHOUT LLS_AUTH_TOKEN! "
                "Anyone who can reach this port can run jobs, read outputs, and delete models. "
                "Set LLS_AUTH_TOKEN or bind to 127.0.0.1 behind Tailscale serve / an authenticating proxy.",
                active_cfg.host,
                active_cfg.port,
            )
        worker.start()
        logger.info(
            "Local LLM Studio ready on %s:%s (data_dir=%s, idle_unload=%ss, offload=%s, auth=%s, torch_in_parent=%s)",
            active_cfg.host,
            active_cfg.port,
            active_cfg.data_dir,
            active_cfg.idle_unload_s,
            active_cfg.offload_mode,
            bool(active_cfg.auth_token),
            "torch" in sys.modules,
        )
        yield
        worker.stop()

    app = FastAPI(title="Local LLM Studio", version=__version__, lifespan=lifespan)
    app.state.cfg = active_cfg
    app.state.registry = registry
    app.state.downloads = downloads
    app.state.worker = worker

    @app.middleware("http")
    async def revalidate_ui_assets(request: Request, call_next):
        # The UI and its API change together. Make browsers revalidate the page and its
        # assets on every load (cheap 304s via ETag) so an upgrade never leaves a stale
        # app.js talking to a newer server.
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        token = active_cfg.auth_token
        if not token or request.url.path in _AUTH_EXEMPT_PATHS:
            return await call_next(request)

        if is_request_authenticated(request, token):
            return await call_next(request)

        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": "Authentication required"}, status_code=401)
        return RedirectResponse(url="/login", status_code=303)

    if active_cfg.static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(active_cfg.static_dir)), name="static")

    def _model_status(
        adapter,
        *,
        gpu_info: dict[str, Any],
        llm_servers: list[dict[str, Any]],
    ) -> dict[str, Any]:
        meta = adapter.metadata()
        dl_progress = downloads.get_progress(adapter)
        if not adapter.available:
            status = "unavailable"
        elif worker.loaded_model_key == adapter.key:
            status = "loaded"
        elif downloads.is_downloading(adapter.key):
            status = "downloading"
        elif adapter.is_downloaded():
            status = "on_disk"
        else:
            status = "not_downloaded"

        disk_bytes = get_model_cache_bytes(adapter) if adapter.available else 0
        meta["status"] = status
        meta["disk_bytes"] = disk_bytes
        meta["disk_gb"] = round(disk_bytes / (1024**3), 2)
        meta["download"] = dl_progress
        if adapter.available:
            plan = worker.plan_for_adapter(adapter, gpu_info=gpu_info, llm_servers=llm_servers)
            meta["planned_strategy"] = plan.to_dict()
            if status == "loaded":
                meta["loaded_strategy"] = worker.loaded_strategy
        else:
            meta["planned_strategy"] = None
        return meta

    @app.get("/login")
    async def login_page(request: Request):
        if not active_cfg.auth_token or is_request_authenticated(request, active_cfg.auth_token):
            return RedirectResponse(url="/", status_code=303)
        return HTMLResponse(render_login_html())

    @app.post("/auth/login")
    async def auth_login(token: str = Form("")):
        if not active_cfg.auth_token:
            return RedirectResponse(url="/", status_code=303)
        if not verify_token(token.strip(), active_cfg.auth_token):
            return HTMLResponse(render_login_html("Invalid access token."), status_code=401)
        resp = RedirectResponse(url="/", status_code=303)
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=make_session_cookie_value(active_cfg.auth_token),
            httponly=True,
            samesite="lax",
            path="/",
        )
        return resp

    @app.post("/auth/logout")
    async def auth_logout():
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return resp

    @app.get("/")
    async def index():
        index_file = active_cfg.static_dir / "index.html"
        if not index_file.is_file():
            return JSONResponse({"status": "ok", "message": "Static UI not found"})
        html = index_file.read_text(encoding="utf-8")
        # Stamp asset URLs with a content hash so a browser holding an old copy fetches the new one.
        for asset in ("app.js", "style.css"):
            asset_path = active_cfg.static_dir / asset
            if asset_path.is_file():
                digest = hashlib.sha256(asset_path.read_bytes()).hexdigest()[:12]
                html = html.replace(f'"/static/{asset}"', f'"/static/{asset}?v={digest}"')
        return HTMLResponse(html)

    @app.get("/api/models")
    async def api_list_models():
        gpu_info = get_gpu_status(worker_pid=worker.child_pid, cfg=active_cfg)
        llm_srvs = get_llm_servers_status(active_cfg)
        return {
            "models": [
                _model_status(a, gpu_info=gpu_info, llm_servers=llm_srvs)
                for a in list_adapters(registry=registry)
            ]
        }

    @app.post("/api/models/{key}/download", status_code=202)
    async def api_download_model(key: str):
        adapter = get_adapter(key, registry=registry)
        if adapter is None:
            raise HTTPException(status_code=404, detail=f"Unknown model: {key}")
        if not adapter.available:
            raise HTTPException(status_code=409, detail=adapter.unavailable_reason)
        try:
            progress = downloads.start_download(adapter)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"model_key": key, "status": "downloading", "download": progress}

    @app.delete("/api/models/{key}")
    async def api_delete_model(key: str):
        adapter = get_adapter(key, registry=registry)
        if adapter is None:
            raise HTTPException(status_code=404, detail=f"Unknown model: {key}")
        if not adapter.available:
            raise HTTPException(status_code=400, detail="Unavailable model has no files on disk")
        if worker.is_model_busy_or_loaded(key):
            raise HTTPException(
                status_code=409,
                detail=f"Cannot delete '{adapter.name}' while it is loaded or queued. Release GPU first.",
            )
        if downloads.is_downloading(key):
            raise HTTPException(
                status_code=409,
                detail=f"Cannot delete '{adapter.name}' while it is downloading.",
            )
        result = downloads.delete_model(adapter)
        return {"model_key": key, **result}

    @app.post("/api/jobs", status_code=202)
    async def api_submit_job(
        model_key: str = Form(...),
        task: str = Form("text-to-image"),
        params: str = Form("{}"),
        batch_count: int = Form(1),
        image: UploadFile | None = File(None),
    ):
        adapter = get_adapter(model_key, registry=registry)
        if adapter is None:
            raise HTTPException(status_code=404, detail=f"Unknown model: {model_key}")
        if not adapter.available:
            raise HTTPException(status_code=409, detail=adapter.unavailable_reason)
        if not adapter.is_downloaded():
            raise HTTPException(
                status_code=409,
                detail=f"Model '{adapter.name}' is not downloaded yet. Download it first.",
            )

        try:
            parsed_params = json.loads(params) if params else {}
            if not isinstance(parsed_params, dict):
                raise ValueError("params must be a JSON object")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid params JSON: {exc}")

        pil_image: Image.Image | None = None
        if image is not None:
            if "image-edit" not in adapter.tasks:
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{adapter.name}' does not support image editing.",
                )
            max_bytes = active_cfg.max_upload_bytes
            raw = await image.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded image exceeds maximum allowed size of {active_cfg.max_upload_mb} MB.",
                )
            if raw:
                try:
                    im = Image.open(io.BytesIO(raw))
                    w, h = im.size
                    if w * h > active_cfg.max_image_pixels:
                        raise HTTPException(
                            status_code=400,
                            detail=(
                                f"Input image dimensions {w}x{h} ({w * h:,} px) exceed maximum "
                                f"allowed pixel count ({active_cfg.max_image_pixels:,} px)."
                            ),
                        )
                    im.load()
                    pil_image = im
                except HTTPException:
                    raise
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid input image: {exc}")

        count = max(1, min(int(batch_count), 8))
        raw_seed = parsed_params.get("seed")
        if raw_seed is None or raw_seed == "" or int(raw_seed) < 0:
            base_seed = random.randint(0, 2**31 - 1)
        else:
            base_seed = int(raw_seed) & 0x7FFFFFFF

        created_jobs = []
        for idx in range(count):
            job_params = dict(parsed_params)
            job_params["seed"] = (base_seed + idx) & 0x7FFFFFFF
            img_copy = pil_image.copy() if pil_image is not None else None
            job = worker.submit(
                model_key=model_key,
                task=task,
                params=job_params,
                input_image=img_copy,
            )
            created_jobs.append(worker.get_job(job.id))

        return {
            "job": created_jobs[0],
            "jobs": created_jobs,
        }

    @app.get("/api/jobs")
    async def api_list_jobs(limit: int = Query(30, ge=1, le=200)):
        return {"jobs": worker.list_jobs(limit=limit)}

    @app.get("/api/jobs/{job_id}")
    async def api_get_job(job_id: str):
        job = worker.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.post("/api/jobs/{job_id}/cancel")
    async def api_cancel_job(job_id: str):
        job = worker.cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/gallery")
    async def api_list_gallery(
        modality: str | None = Query(None),
        limit: int = Query(200, ge=1, le=500),
    ):
        return {"items": list_gallery(modality=modality, limit=limit, cfg=active_cfg)}

    @app.delete("/api/gallery/{job_id}")
    async def api_delete_gallery_item(job_id: str):
        ok = delete_gallery_item(job_id, cfg=active_cfg)
        if not ok:
            raise HTTPException(status_code=404, detail="Gallery item not found")
        return {"deleted": True, "job_id": job_id}

    @app.get("/api/outputs/{date_str}/{filename}")
    async def api_get_output(date_str: str, filename: str):
        path = resolve_output_file(date_str, filename, cfg=active_cfg)
        if path is None:
            raise HTTPException(status_code=404, detail="Output file not found")
        return FileResponse(path)

    @app.get("/api/status")
    async def api_status():
        w = worker.get_worker_status()
        gpu = get_gpu_status(worker_pid=w.get("worker_pid"), cfg=active_cfg)
        llm_srvs = get_llm_servers_status(active_cfg)
        disk = get_disk_status(active_cfg)
        return {
            "gpu": gpu,
            "llm_servers": llm_srvs,
            "disk": disk,
            "worker": w,
            "auth_enabled": bool(active_cfg.auth_token),
            "config": {
                "offload_mode": active_cfg.offload_mode,
                "vram_reserve_gb": active_cfg.vram_reserve_gb,
                "ram_reserve_gb": active_cfg.ram_reserve_gb,
                "cuda_device": active_cfg.cuda_device,
                "vram_limit_gb": active_cfg.vram_limit_gb,
                "min_vram_override_gb": active_cfg.min_vram_override_gb,
            },
        }

    @app.post("/api/gpu/release")
    async def api_release_gpu():
        res = worker.release_gpu()
        return {**res, "gpu": get_gpu_status(worker_pid=worker.child_pid, cfg=active_cfg)}

    @app.post("/api/gpu/unload-llm")
    async def api_unload_llm(req: UnloadLLMRequest):
        result = unload_llm_server(req.server_id, model_id=req.model, cfg=active_cfg)
        if not result.get("ok"):
            raise HTTPException(status_code=502, detail=result.get("error") or result.get("errors"))
        return {**result, "gpu": get_gpu_status(worker_pid=worker.child_pid, cfg=active_cfg)}

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(
        "local_llm_studio.server:app",
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
