from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import scan_cache_dir

from .config import Settings, settings
from .gpu import get_disk_status, get_hf_cache_dir
from .models.base import BaseModelAdapter

logger = logging.getLogger(__name__)


def _repo_cache_dir(repo_id: str) -> Path:
    safe = "models--" + repo_id.replace("/", "--")
    return get_hf_cache_dir() / safe


def get_model_cache_bytes(adapter: BaseModelAdapter) -> int:
    total = 0
    for spec in adapter.download_specs:
        blobs = _repo_cache_dir(spec.repo_id) / "blobs"
        if not blobs.is_dir():
            continue
        try:
            for entry in blobs.iterdir():
                try:
                    if entry.is_file():
                        total += entry.stat().st_size
                except OSError:
                    pass
        except OSError:
            pass
    return total


@dataclass
class DownloadState:
    model_key: str
    active: bool = False
    started_at: float = 0.0
    finished_at: float | None = None
    expected_bytes: int = 0
    streamed_bytes: int = 0
    message: str = ""
    error: str | None = None


class DownloadManager:
    def __init__(self, cfg: Settings | None = None) -> None:
        self._cfg = cfg or settings
        self._lock = threading.Lock()
        self._states: dict[str, DownloadState] = {}

    def is_downloading(self, model_key: str) -> bool:
        with self._lock:
            st = self._states.get(model_key)
            return bool(st and st.active)

    def get_progress(self, adapter: BaseModelAdapter) -> dict[str, Any] | None:
        with self._lock:
            st = self._states.get(adapter.key)
            if st is None:
                return None
            active = st.active
            expected = st.expected_bytes or int(adapter.approx_size_gb * (1024**3))
            streamed = st.streamed_bytes
            message = st.message
            error = st.error
            started_at = st.started_at
            finished_at = st.finished_at

        disk_bytes = get_model_cache_bytes(adapter)
        downloaded = max(disk_bytes, streamed) if active else disk_bytes
        if active:
            pct = min(99.0, round((downloaded / expected) * 100.0, 1)) if expected > 0 else 0.0
        elif error:
            pct = min(99.0, round((downloaded / expected) * 100.0, 1)) if expected > 0 else 0.0
        else:
            pct = 100.0

        return {
            "active": active,
            "downloaded_bytes": downloaded,
            "expected_bytes": expected,
            "downloaded_gb": round(downloaded / (1024**3), 2),
            "expected_gb": round(expected / (1024**3), 2),
            "percent": pct,
            "message": message,
            "error": error,
            "started_at": started_at,
            "finished_at": finished_at,
        }

    def start_download(self, adapter: BaseModelAdapter) -> dict[str, Any]:
        if not adapter.available:
            raise ValueError(f"Model '{adapter.key}' is unavailable: {adapter.unavailable_reason}")

        with self._lock:
            existing = self._states.get(adapter.key)
            if existing and existing.active:
                raise RuntimeError(f"Model '{adapter.key}' is already downloading")

            disk = get_disk_status(self._cfg)
            already_gb = get_model_cache_bytes(adapter) / (1024**3)
            remaining_gb = max(0.0, adapter.approx_size_gb - already_gb)
            projected_free_gb = disk["free_gb"] - remaining_gb
            if projected_free_gb < self._cfg.min_free_gb:
                raise RuntimeError(
                    f"Refusing download for {adapter.name}: ~{remaining_gb:.1f} GB needed, "
                    f"{disk['free_gb']:.1f} GB free, which would leave {projected_free_gb:.1f} GB "
                    f"(below disk floor of {self._cfg.min_free_gb:.1f} GB)."
                )

            st = DownloadState(
                model_key=adapter.key,
                active=True,
                started_at=time.time(),
                expected_bytes=int(adapter.approx_size_gb * (1024**3)),
                streamed_bytes=get_model_cache_bytes(adapter),
                message="Starting download...",
                error=None,
            )
            self._states[adapter.key] = st

        def _run() -> None:
            def _progress_msg(msg: str) -> None:
                with self._lock:
                    if adapter.key in self._states:
                        self._states[adapter.key].message = msg

            def _add_bytes(n: int) -> None:
                with self._lock:
                    if adapter.key in self._states:
                        self._states[adapter.key].streamed_bytes += n

            try:
                logger.info("Starting download for %s", adapter.key)
                adapter.download(progress_cb=_progress_msg, bytes_cb=_add_bytes)
                with self._lock:
                    st_ref = self._states[adapter.key]
                    st_ref.active = False
                    st_ref.finished_at = time.time()
                    st_ref.message = "Download complete"
                    st_ref.error = None
                logger.info("Finished download for %s", adapter.key)
            except Exception as exc:
                logger.exception("Download failed for %s", adapter.key)
                with self._lock:
                    st_ref = self._states[adapter.key]
                    st_ref.active = False
                    st_ref.finished_at = time.time()
                    st_ref.message = "Download failed"
                    st_ref.error = str(exc)

        thread = threading.Thread(target=_run, name=f"dl-{adapter.key}", daemon=True)
        thread.start()
        return self.get_progress(adapter) or {}

    def delete_model(self, adapter: BaseModelAdapter) -> dict[str, Any]:
        if self.is_downloading(adapter.key):
            raise RuntimeError(f"Cannot delete '{adapter.key}' while it is downloading")

        repo_ids = {spec.repo_id for spec in adapter.download_specs}
        cache_info = scan_cache_dir()
        hashes_to_delete: list[str] = []
        freed_bytes = 0
        for repo in cache_info.repos:
            if repo.repo_id in repo_ids:
                for rev in repo.revisions:
                    hashes_to_delete.append(rev.commit_hash)
                    freed_bytes += rev.size_on_disk

        if hashes_to_delete:
            strategy = cache_info.delete_revisions(*hashes_to_delete)
            freed_bytes = strategy.expected_freed_size
            strategy.execute()

        with self._lock:
            self._states.pop(adapter.key, None)

        return {
            "deleted": len(hashes_to_delete) > 0,
            "revisions_deleted": len(hashes_to_delete),
            "freed_bytes": freed_bytes,
            "freed_gb": round(freed_bytes / (1024**3), 2),
        }
