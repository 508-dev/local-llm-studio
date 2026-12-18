from __future__ import annotations

import collections
import json
import logging
import os
import select
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from .config import Settings, settings
from .gpu import get_gpu_status
from .llm_servers import get_llm_servers_status
from .models.base import BaseModelAdapter
from .models.registry import build_registry, get_adapter
from .planner import STRATEGY_GPU, STRATEGY_MODEL_OFFLOAD, STRATEGY_SEQ_OFFLOAD, StrategyPlan, plan_strategy
from .storage import allocate_output_paths, build_sidecar_record, ensure_outputs_dir, write_sidecar

logger = logging.getLogger(__name__)

_EXT_BY_MODALITY = {
    "image": "png",
    "video": "mp4",
    "music": "wav",
}

_STRATEGY_LABELS = {
    STRATEGY_GPU: "GPU",
    STRATEGY_MODEL_OFFLOAD: "offload: slower",
    STRATEGY_SEQ_OFFLOAD: "seq offload: very slow",
    "cpu": "CPU",
}

CANCEL_KILL_TIMEOUT_S = 15.0


@dataclass
class Job:
    id: str
    model_key: str
    model_name: str
    modality: str
    task: str
    params: dict[str, Any]
    input_image_path: Path | None = None
    has_input_image: bool = False
    status: str = "queued"  # queued | loading | running | completed | cancelled | failed
    stage: str = "Queued"
    step: int = 0
    total_steps: int = 0
    eta_s: float | None = None
    error: str | None = None
    error_code: str | None = None
    memory_strategy: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: str | None = None
    finished_at: str | None = None
    cold_load_s: float = 0.0
    generation_s: float = 0.0
    peak_vram_gb: float = 0.0
    peak_ram_gb: float | None = None
    record: dict[str, Any] | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _step_start_ts: float | None = None

    def to_dict(self, queue_position: int | None = None) -> dict[str, Any]:
        return {
            "id": self.id,
            "model_key": self.model_key,
            "model_name": self.model_name,
            "modality": self.modality,
            "task": self.task,
            "params": self.params,
            "has_input_image": self.has_input_image,
            "status": self.status,
            "stage": self.stage,
            "memory_strategy": self.memory_strategy,
            "memory_strategy_label": _STRATEGY_LABELS.get(self.memory_strategy or "", self.memory_strategy),
            "queue_position": queue_position,
            "step": self.step,
            "total_steps": self.total_steps,
            "progress": round(self.step / self.total_steps, 4) if self.total_steps > 0 else None,
            "eta_s": round(self.eta_s, 1) if self.eta_s is not None else None,
            "error": self.error,
            "error_code": self.error_code,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "timings": {
                "cold_load_s": round(self.cold_load_s, 3),
                "generation_s": round(self.generation_s, 3),
            },
            "peak_vram_gb": round(self.peak_vram_gb, 3),
            "peak_ram_gb": round(self.peak_ram_gb, 3) if self.peak_ram_gb is not None else None,
            "record": self.record,
        }


class _ChildHandle:
    """Wrapper around the isolated CUDA worker subprocess and its JSON pipe FDs."""

    def __init__(self, cfg: Settings) -> None:
        cmd_r, cmd_w = os.pipe()
        evt_r, evt_w = os.pipe()
        child_env = dict(os.environ)
        child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        child_env["LLS_CUDA_DEVICE"] = str(cfg.cuda_device)
        child_env["LLS_QWEN_TEXT_ENCODER"] = cfg.qwen_text_encoder
        if cfg.enable_fake_model:
            child_env["LLS_ENABLE_FAKE_MODEL"] = "1"
        if cfg.vram_limit_gb is not None:
            child_env["LLS_VRAM_LIMIT_GB"] = str(cfg.vram_limit_gb)

        try:
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "local_llm_studio.gpu_child",
                    "--cmd-fd",
                    str(cmd_r),
                    "--evt-fd",
                    str(evt_w),
                ],
                pass_fds=(cmd_r, evt_w),
                close_fds=True,
                env=child_env,
            )
        except Exception:
            for fd in (cmd_r, cmd_w, evt_r, evt_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise

        os.close(cmd_r)
        os.close(evt_w)
        self.cmd_w = os.fdopen(cmd_w, "w", encoding="utf-8", buffering=1)
        self.evt_fd = evt_r
        self._buf = b""
        self._send_lock = threading.Lock()
        self.oom_score_adj: int | None = None

    @property
    def pid(self) -> int:
        return self.proc.pid

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def send(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._send_lock:
            self.cmd_w.write(line)
            self.cmd_w.flush()

    def read_event(self, timeout: float = 0.25) -> tuple[str, dict[str, Any] | None]:
        """Return ('event', dict), ('timeout', None), or ('eof', None)."""
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                raw = self._buf[:nl]
                self._buf = self._buf[nl + 1 :]
                if not raw.strip():
                    continue
                return ("event", json.loads(raw.decode("utf-8")))

            rlist, _, _ = select.select([self.evt_fd], [], [], timeout)
            if not rlist:
                return ("timeout", None)
            chunk = os.read(self.evt_fd, 65536)
            if not chunk:
                return ("eof", None)
            self._buf += chunk

    def wait_ready(self, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            kind, ev = self.read_event(timeout=0.25)
            if kind == "event" and ev and ev.get("event") == "ready":
                self.oom_score_adj = ev.get("oom_score_adj")
                return
            if kind == "eof":
                rc = self.wait_reap()
                raise RuntimeError(f"Worker child process exited before becoming ready (code {rc})")
        self.kill()
        raise RuntimeError("Timed out waiting for worker child process startup")

    def wait_reap(self, timeout: float = 5.0) -> int | None:
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return self.proc.wait(timeout=5.0)

    def shutdown(self, timeout: float = 3.0) -> None:
        if self.is_alive():
            try:
                self.send({"cmd": "shutdown"})
            except Exception:
                pass
            try:
                self.cmd_w.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                logger.warning("Worker child PID %d did not exit cleanly; sending SIGKILL", self.pid)
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        self.close_fds()

    def kill(self) -> int | None:
        try:
            if self.is_alive():
                self.proc.kill()
            rc = self.proc.wait(timeout=5.0)
        except Exception:
            rc = self.proc.poll()
        self.close_fds()
        return rc

    def close_fds(self) -> None:
        try:
            self.cmd_w.close()
        except Exception:
            pass
        if self.evt_fd >= 0:
            try:
                os.close(self.evt_fd)
            except OSError:
                pass
            self.evt_fd = -1


def _describe_child_death(returncode: int | None) -> tuple[str, str]:
    if returncode is None:
        return ("Worker process died unexpectedly.", "WORKER_CRASHED")
    if returncode < 0:
        sig = -returncode
        try:
            sig_name = signal.Signals(sig).name
        except ValueError:
            sig_name = f"SIG{sig}"
        if sig == signal.SIGKILL:
            return (
                f"Worker process was killed ({sig_name} — OOM-killed or terminated externally). "
                "The server remains healthy; retry or free memory.",
                "WORKER_KILLED",
            )
        return (
            f"Worker process crashed ({sig_name}). The server remains healthy.",
            "WORKER_CRASHED",
        )
    return (
        f"Worker process exited unexpectedly with exit code {returncode}.",
        "WORKER_CRASHED",
    )


class GPUWorker:
    """Single-worker orchestrator running all model/CUDA work in an isolated child subprocess.

    The parent process never imports torch or initializes CUDA, so when the child
    exits (idle timeout, Release GPU, model switch, or crash) the app holds 0 MiB VRAM.
    """

    def __init__(
        self,
        cfg: Settings | None = None,
        registry: dict[str, BaseModelAdapter] | None = None,
    ) -> None:
        self._cfg = cfg or settings
        self._registry = registry if registry is not None else build_registry(self._cfg)

        self._cond = threading.Condition()
        self._queue: collections.deque[Job] = collections.deque()
        self._jobs: dict[str, Job] = {}
        self._job_order: collections.deque[str] = collections.deque(maxlen=200)
        self._current_job: Job | None = None

        self._gpu_lock = threading.Lock()
        self._child: _ChildHandle | None = None
        self._loaded_key: str | None = None
        self._loaded_name: str | None = None
        self._loaded_strategy: str | None = None
        self._last_used_mono: float | None = None
        self._release_requested = False

        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="gpu-worker", daemon=True)
        self._idle_thread = threading.Thread(target=self._idle_loop, name="idle-unloader", daemon=True)

    def start(self) -> None:
        if not self._worker_thread.is_alive():
            self._worker_thread.start()
        if not self._idle_thread.is_alive():
            self._idle_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        with self._gpu_lock:
            self._stop_child_locked(reason="server shutdown")

    @property
    def loaded_model_key(self) -> str | None:
        if self._child is None or not self._child.is_alive():
            return None
        return self._loaded_key

    @property
    def loaded_strategy(self) -> str | None:
        if self._child is None or not self._child.is_alive():
            return None
        return self._loaded_strategy

    @property
    def child_pid(self) -> int | None:
        child = self._child
        if child is not None and child.is_alive():
            return child.pid
        return None

    def is_model_busy_or_loaded(self, model_key: str) -> bool:
        if self.loaded_model_key == model_key:
            return True
        with self._cond:
            if self._current_job and self._current_job.model_key == model_key:
                return True
            if any(j.model_key == model_key for j in self._queue):
                return True
        return False

    def plan_for_adapter(
        self,
        adapter: BaseModelAdapter,
        *,
        gpu_info: dict[str, Any] | None = None,
        llm_servers: list[dict[str, Any]] | None = None,
    ) -> StrategyPlan:
        if not adapter.uses_cuda:
            return StrategyPlan(
                ok=True,
                strategy="cpu",
                label="CPU",
                reason="CPU-only model.",
                required_vram_gb=0.0,
                required_ram_gb=0.0,
                usable_vram_gb=None,
                usable_ram_gb=None,
            )

        info = gpu_info if gpu_info is not None else get_gpu_status(worker_pid=None, cfg=self._cfg)
        srvs = llm_servers if llm_servers is not None else get_llm_servers_status(self._cfg)
        free_vram = info["free_gb"] if info.get("available") else None
        avail_ram = info.get("ram_available_gb")
        qwen_te = self._cfg.qwen_text_encoder if adapter.key == "qwen-image-2.1-turbo" else None

        return plan_strategy(
            model_name=adapter.name,
            profile=adapter.memory_profile,
            free_vram_gb=free_vram,
            avail_ram_gb=avail_ram,
            vram_reserve_gb=self._cfg.vram_reserve_gb,
            ram_reserve_gb=self._cfg.ram_reserve_gb,
            requested_mode=self._cfg.offload_for_model(adapter.key),
            vram_limit_gb=self._cfg.vram_limit_gb,
            min_vram_override_gb=self._cfg.min_vram_override_gb,
            gpu_info=info,
            llm_servers=srvs,
            qwen_te_mode=qwen_te,
        )

    def get_worker_status(self) -> dict[str, Any]:
        with self._cond:
            queue_len = len(self._queue)
            current = self._current_job
            current_id = current.id if current else None
            current_model = current.model_key if current else None
            busy = current is not None

        child = self._child
        child_alive = child is not None and child.is_alive()
        loaded_key = self._loaded_key if child_alive else None
        loaded_name = self._loaded_name if child_alive else None
        loaded_strat = self._loaded_strategy if child_alive else None
        remaining: int | None = None
        if (
            loaded_key is not None
            and not busy
            and queue_len == 0
            and self._last_used_mono is not None
            and self._cfg.idle_unload_s > 0
        ):
            elapsed = time.monotonic() - self._last_used_mono
            remaining = max(0, int(round(self._cfg.idle_unload_s - elapsed)))

        return {
            "loaded_model_key": loaded_key,
            "loaded_model_name": loaded_name,
            "loaded_strategy": loaded_strat,
            "loaded_strategy_label": _STRATEGY_LABELS.get(loaded_strat or "", loaded_strat),
            "worker_pid": child.pid if child_alive else None,
            "worker_oom_score_adj": child.oom_score_adj if child_alive else None,
            "busy": busy,
            "current_job_id": current_id,
            "current_job_model": current_model,
            "queue_length": queue_len,
            "idle_unload_s": self._cfg.idle_unload_s,
            "idle_unload_remaining_s": remaining,
        }

    def submit(
        self,
        *,
        model_key: str,
        task: str,
        params: dict[str, Any],
        input_image: Image.Image | None = None,
    ) -> Job:
        adapter = get_adapter(model_key, registry=self._registry)
        if adapter is None:
            raise KeyError(f"Unknown model: {model_key}")
        if not adapter.available:
            raise ValueError(f"Model '{model_key}' is unavailable: {adapter.unavailable_reason}")
        if not adapter.is_downloaded():
            raise RuntimeError(f"Model '{model_key}' is not downloaded yet")

        job_id = uuid.uuid4().hex[:12]
        input_path: Path | None = None
        if input_image is not None:
            tmp_dir = ensure_outputs_dir(self._cfg) / ".tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            input_path = tmp_dir / f"{job_id}_input.png"
            input_image.save(input_path, format="PNG")

        job = Job(
            id=job_id,
            model_key=adapter.key,
            model_name=adapter.name,
            modality=adapter.modality,
            task=task,
            params=dict(params),
            input_image_path=input_path,
            has_input_image=input_path is not None,
        )
        with self._cond:
            self._jobs[job_id] = job
            self._job_order.append(job_id)
            self._queue.append(job)
            self._cond.notify_all()
        return job

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            qpos = self._queue_position_locked(job_id)
            return job.to_dict(queue_position=qpos)

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._cond:
            ids = list(reversed(self._job_order))[:limit]
            return [
                self._jobs[jid].to_dict(queue_position=self._queue_position_locked(jid))
                for jid in ids
                if jid in self._jobs
            ]

    def _queue_position_locked(self, job_id: str) -> int | None:
        if self._current_job and self._current_job.id == job_id:
            return 0
        for idx, j in enumerate(self._queue, start=1):
            if j.id == job_id:
                return idx
        return None

    def _cleanup_input_image(self, job: Job) -> None:
        if job.input_image_path is not None:
            try:
                job.input_image_path.unlink(missing_ok=True)
            except OSError:
                pass
            job.input_image_path = None

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in ("completed", "failed", "cancelled"):
                return job.to_dict(queue_position=None)

            for idx, qj in enumerate(self._queue):
                if qj.id == job_id:
                    del self._queue[idx]
                    job.cancel_event.set()
                    job.status = "cancelled"
                    job.stage = "Cancelled"
                    job.finished_at = datetime.now(timezone.utc).isoformat()
                    self._cleanup_input_image(job)
                    return job.to_dict(queue_position=None)

            job.cancel_event.set()
            job.stage = "Cancelling..."
            return job.to_dict(queue_position=0)

    def release_gpu(self) -> dict[str, Any]:
        """Exit the worker child subprocess so the app holds 0 MiB VRAM."""
        with self._cond:
            if self._current_job is not None:
                self._release_requested = True
                return {
                    "released": False,
                    "scheduled": True,
                    "message": "Will release GPU after active job finishes.",
                }

        with self._gpu_lock:
            released_key = self._stop_child_locked(reason="manual release")
        return {
            "released": released_key is not None,
            "scheduled": False,
            "unloaded_model": released_key,
        }

    def _stop_child_locked(self, reason: str) -> str | None:
        child = self._child
        key = self._loaded_key
        self._child = None
        self._loaded_key = None
        self._loaded_name = None
        self._loaded_strategy = None
        self._last_used_mono = None
        if child is not None:
            logger.info("Stopping worker child PID %d (model=%s, reason=%s)", child.pid, key, reason)
            child.shutdown(timeout=3.0)
        return key

    def _idle_loop(self) -> None:
        while not self._stop_event.wait(1.0):
            if self._cfg.idle_unload_s <= 0:
                continue
            if self._child is None or self._last_used_mono is None:
                continue
            with self._cond:
                if self._current_job is not None or len(self._queue) > 0:
                    continue
            elapsed = time.monotonic() - self._last_used_mono
            if elapsed >= self._cfg.idle_unload_s:
                if self._gpu_lock.acquire(blocking=False):
                    try:
                        with self._cond:
                            if self._current_job is not None or len(self._queue) > 0:
                                continue
                        if self._child is not None and self._last_used_mono is not None:
                            if (time.monotonic() - self._last_used_mono) >= self._cfg.idle_unload_s:
                                self._stop_child_locked(
                                    reason=f"idle timeout ({self._cfg.idle_unload_s}s)"
                                )
                    finally:
                        self._gpu_lock.release()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._cond:
                while not self._queue and not self._stop_event.is_set():
                    self._cond.wait(timeout=1.0)
                if self._stop_event.is_set():
                    break
                job = self._queue.popleft()
                self._current_job = job

            try:
                self._execute_job(job)
            except Exception:
                logger.exception("Unexpected worker error for job %s", job.id)
                job.status = "failed"
                job.stage = "Failed"
                job.error = "Internal worker error"
                job.finished_at = datetime.now(timezone.utc).isoformat()
            finally:
                self._cleanup_input_image(job)
                with self._cond:
                    self._current_job = None
                    should_release = self._release_requested
                    self._release_requested = False
                if should_release:
                    with self._gpu_lock:
                        self._stop_child_locked(reason="deferred manual release")

    def _mark_cancelled(self, job: Job) -> None:
        job.status = "cancelled"
        job.stage = "Cancelled"
        job.eta_s = None
        job.finished_at = datetime.now(timezone.utc).isoformat()

    def _mark_failed(
        self,
        job: Job,
        error: str,
        error_code: str | None = None,
        stage: str = "Failed",
    ) -> None:
        job.status = "failed"
        job.stage = stage
        job.error = error
        job.error_code = error_code
        job.eta_s = None
        job.finished_at = datetime.now(timezone.utc).isoformat()

    def _execute_job(self, job: Job) -> None:
        adapter = get_adapter(job.model_key, registry=self._registry)
        if adapter is None:
            self._mark_failed(job, f"Unknown model: {job.model_key}")
            return

        if job.cancel_event.is_set():
            self._mark_cancelled(job)
            return

        job.started_at = datetime.now(timezone.utc).isoformat()

        with self._gpu_lock:
            if self._child is not None and not self._child.is_alive():
                logger.warning(
                    "Previous worker child PID %d had exited unexpectedly; cleaning up",
                    self._child.pid,
                )
                self._stop_child_locked(reason="reap dead child")

            need_load = self._child is None or self._loaded_key != adapter.key
            if need_load:
                if self._child is not None:
                    job.stage = f"Unloading {self._loaded_key}..."
                    self._stop_child_locked(reason=f"switching to {adapter.key}")

                plan = self.plan_for_adapter(adapter)
                if not plan.ok or plan.strategy is None:
                    self._mark_failed(
                        job,
                        plan.reason,
                        error_code="INSUFFICIENT_VRAM",
                        stage="Insufficient memory",
                    )
                    return

                if job.cancel_event.is_set():
                    self._mark_cancelled(job)
                    return

                job.memory_strategy = plan.strategy
                job.status = "loading"
                job.stage = f"Starting worker for {adapter.name} ({plan.label})..."
                try:
                    child = _ChildHandle(self._cfg)
                    child.wait_ready(timeout_s=30.0)
                    logger.info(
                        "Spawned worker child PID %d (oom_score_adj=%s) for %s [strategy=%s]",
                        child.pid,
                        child.oom_score_adj,
                        adapter.key,
                        plan.strategy,
                    )
                except Exception as exc:
                    self._mark_failed(
                        job,
                        f"Failed to start worker process: {exc}",
                        error_code="WORKER_CRASHED",
                    )
                    return

                self._child = child
                job.stage = f"Loading {adapter.name} ({plan.label})..."
                device = f"cuda:{self._cfg.cuda_device}" if adapter.uses_cuda else "cpu"
                load_options: dict[str, Any] = {}
                if plan.text_encoder_precision:
                    load_options["text_encoder_precision"] = plan.text_encoder_precision

                try:
                    child.send(
                        {
                            "cmd": "load",
                            "model_key": adapter.key,
                            "job_id": job.id,
                            "device": device,
                            "strategy": plan.strategy,
                            "options": load_options,
                            "vram_limit_gb": self._cfg.vram_limit_gb,
                        }
                    )
                except Exception as exc:
                    self._stop_child_locked(reason="load send error")
                    self._mark_failed(
                        job,
                        f"Failed to communicate with worker: {exc}",
                        error_code="WORKER_CRASHED",
                    )
                    return

                cancel_deadline: float | None = None
                while True:
                    if job.cancel_event.is_set():
                        if cancel_deadline is None:
                            cancel_deadline = time.monotonic() + CANCEL_KILL_TIMEOUT_S
                            try:
                                child.send({"cmd": "cancel", "job_id": job.id})
                            except Exception:
                                pass
                        elif time.monotonic() >= cancel_deadline:
                            logger.warning(
                                "Cancel timeout during load; killing worker child PID %d",
                                child.pid,
                            )
                            child.kill()
                            self._child = None
                            self._loaded_key = None
                            self._loaded_name = None
                            self._loaded_strategy = None
                            self._mark_cancelled(job)
                            return

                    kind, ev = child.read_event(timeout=0.25)
                    if kind == "timeout":
                        continue
                    if kind == "eof":
                        rc = child.wait_reap()
                        child.close_fds()
                        self._child = None
                        self._loaded_key = None
                        self._loaded_name = None
                        self._loaded_strategy = None
                        err_msg, err_code = _describe_child_death(rc)
                        logger.error("Worker child died while loading %s: %s", adapter.key, err_msg)
                        self._mark_failed(job, err_msg, error_code=err_code)
                        return

                    assert ev is not None
                    etype = ev.get("event")
                    if etype == "loaded":
                        job.cold_load_s = float(ev.get("cold_load_s", 0.0))
                        self._loaded_key = adapter.key
                        self._loaded_name = adapter.name
                        self._loaded_strategy = str(ev.get("strategy") or plan.strategy)
                        job.memory_strategy = self._loaded_strategy
                        self._last_used_mono = time.monotonic()
                        break
                    if etype == "load_failed":
                        err_msg = str(ev.get("error") or "Model load failed")
                        err_code = ev.get("error_code")
                        self._stop_child_locked(reason="load failed")
                        self._mark_failed(job, err_msg, error_code=err_code)
                        return
            else:
                job.memory_strategy = self._loaded_strategy

            if job.cancel_event.is_set():
                self._mark_cancelled(job)
                return

            child = self._child
            assert child is not None

            ext = _EXT_BY_MODALITY.get(adapter.modality, "bin")
            date_str, media_path, sidecar_path = allocate_output_paths(job.id, ext, cfg=self._cfg)

            job.status = "running"
            job.stage = "Preparing..."
            job._step_start_ts = None

            try:
                child.send(
                    {
                        "cmd": "run",
                        "job_id": job.id,
                        "model_key": adapter.key,
                        "params": job.params,
                        "output_path": str(media_path),
                        "input_image_path": str(job.input_image_path) if job.input_image_path else None,
                    }
                )
            except Exception as exc:
                self._stop_child_locked(reason="run send error")
                self._mark_failed(
                    job,
                    f"Failed to send job to worker: {exc}",
                    error_code="WORKER_CRASHED",
                )
                return

            cancel_sent = False
            cancel_deadline = None

            while True:
                if job.cancel_event.is_set():
                    if not cancel_sent:
                        cancel_sent = True
                        cancel_deadline = time.monotonic() + CANCEL_KILL_TIMEOUT_S
                        try:
                            child.send({"cmd": "cancel", "job_id": job.id})
                        except Exception:
                            pass
                    elif cancel_deadline is not None and time.monotonic() >= cancel_deadline:
                        logger.warning(
                            "Cancel timeout (%ss) for job %s; killing worker child PID %d",
                            CANCEL_KILL_TIMEOUT_S,
                            job.id,
                            child.pid,
                        )
                        child.kill()
                        self._child = None
                        self._loaded_key = None
                        self._loaded_name = None
                        self._loaded_strategy = None
                        self._last_used_mono = None
                        self._mark_cancelled(job)
                        return

                kind, ev = child.read_event(timeout=0.25)
                if kind == "timeout":
                    continue
                if kind == "eof":
                    rc = child.wait_reap()
                    child.close_fds()
                    self._child = None
                    self._loaded_key = None
                    self._loaded_name = None
                    self._loaded_strategy = None
                    self._last_used_mono = None
                    if cancel_sent:
                        self._mark_cancelled(job)
                        return
                    err_msg, err_code = _describe_child_death(rc)
                    logger.error("Worker child died during job %s: %s", job.id, err_msg)
                    self._mark_failed(job, err_msg, error_code=err_code)
                    return

                assert ev is not None
                etype = ev.get("event")

                if etype == "progress":
                    step = int(ev.get("step", 0))
                    total = int(ev.get("total_steps", 0))
                    stage = ev.get("stage")
                    now = time.perf_counter()
                    if step == 0:
                        job.step = 0
                        job.total_steps = total
                        if stage:
                            job.stage = stage
                        job._step_start_ts = now
                    else:
                        if job._step_start_ts is None:
                            job._step_start_ts = now
                        job.step = step
                        job.total_steps = total
                        if stage:
                            job.stage = stage
                        elapsed = now - job._step_start_ts
                        if step > 0 and total > step and elapsed > 0:
                            job.eta_s = (elapsed / step) * (total - step)
                        else:
                            job.eta_s = 0.0
                    continue

                if etype == "cancelled":
                    self._last_used_mono = time.monotonic()
                    self._mark_cancelled(job)
                    return

                if etype == "failed":
                    err_msg = str(ev.get("error") or "Generation failed")
                    err_code = ev.get("error_code")
                    if err_code == "CUDA_OOM":
                        self._stop_child_locked(reason="CUDA OOM cleanup")
                    else:
                        self._last_used_mono = time.monotonic()
                    self._mark_failed(job, err_msg, error_code=err_code)
                    return

                if etype == "completed":
                    job.generation_s = float(ev.get("generation_s", 0.0))
                    job.peak_vram_gb = float(ev.get("peak_vram_gb", 0.0))
                    job.peak_ram_gb = (
                        float(ev["peak_ram_gb"]) if ev.get("peak_ram_gb") is not None else None
                    )
                    job.memory_strategy = str(ev.get("memory_strategy") or job.memory_strategy or "")
                    resolved_params = dict(ev.get("resolved_params") or job.params)
                    out = ev.get("output") or {}
                    out_path = Path(out.get("path", str(media_path)))

                    record = build_sidecar_record(
                        job_id=job.id,
                        date_str=date_str,
                        media_path=out_path,
                        model_key=adapter.key,
                        model_name=adapter.name,
                        modality=adapter.modality,
                        task=job.task,
                        params=resolved_params,
                        cold_load_s=job.cold_load_s,
                        generation_s=job.generation_s,
                        peak_vram_gb=job.peak_vram_gb,
                        media_type=str(out.get("media_type") or "application/octet-stream"),
                        width=out.get("width"),
                        height=out.get("height"),
                        duration_s=out.get("duration_s"),
                        fps=out.get("fps"),
                        sample_rate=out.get("sample_rate"),
                        has_input_image=job.has_input_image,
                        memory_strategy=job.memory_strategy,
                        peak_ram_gb=job.peak_ram_gb,
                        extra=out.get("sidecar_extra"),
                    )
                    write_sidecar(sidecar_path, record)

                    job.params = resolved_params
                    job.record = record
                    job.eta_s = 0.0
                    if job.total_steps > 0:
                        job.step = job.total_steps
                    job.status = "completed"
                    job.stage = "Completed"
                    job.finished_at = datetime.now(timezone.utc).isoformat()
                    self._last_used_mono = time.monotonic()
                    return
