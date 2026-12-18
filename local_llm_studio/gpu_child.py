from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import resource
import sys
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

from .config import load_settings
from .models.base import BaseModelAdapter, JobCancelledError
from .models.registry import build_registry, get_adapter
from .planner import STRATEGY_GPU

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s:%(process)d] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("local_llm_studio.gpu_child")


def _raise_oom_score_adj(target: int = 800) -> int | None:
    """Make the GPU child more likely to be chosen by the Linux OOM killer than the server parent."""
    path = Path("/proc/self/oom_score_adj")
    try:
        current = int(path.read_text(encoding="utf-8").strip())
        if current < target:
            path.write_text(f"{target}\n", encoding="utf-8")
            return target
        return current
    except Exception as exc:
        logger.warning("Could not adjust oom_score_adj: %s", exc)
        return None


def _peak_rss_gb() -> float:
    """Return peak resident set size of this process in GiB (Linux ru_maxrss is KiB)."""
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss_kib / (1024.0 * 1024.0), 3)


def _apply_vram_limit(device: str, vram_limit_gb: float | None) -> None:
    if vram_limit_gb is None or vram_limit_gb <= 0:
        return
    import torch

    if not torch.cuda.is_available():
        return
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else 0
    total_bytes = torch.cuda.get_device_properties(dev_idx).total_memory
    limit_bytes = vram_limit_gb * (1024**3)
    fraction = max(0.05, min(1.0, limit_bytes / float(total_bytes)))
    torch.cuda.set_per_process_memory_fraction(fraction, device=dev_idx)
    os.environ["LLS_VRAM_LIMIT_GB"] = str(vram_limit_gb)
    logger.info(
        "Applied VRAM limit %.2f GiB on %s (fraction=%.4f of %.2f GiB)",
        vram_limit_gb,
        device,
        fraction,
        total_bytes / (1024**3),
    )


def main() -> int:
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    parser = argparse.ArgumentParser(description="Local LLM Studio isolated model worker")
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--evt-fd", type=int, required=True)
    args = parser.parse_args()

    cfg = load_settings()
    registry = build_registry(cfg)
    oom_adj = _raise_oom_score_adj(800)

    cmd_stream = os.fdopen(args.cmd_fd, "r", encoding="utf-8", buffering=1)
    evt_stream = os.fdopen(args.evt_fd, "w", encoding="utf-8", buffering=1)
    evt_lock = threading.Lock()

    def send_event(payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with evt_lock:
            try:
                evt_stream.write(line)
                evt_stream.flush()
            except BrokenPipeError:
                pass

    work_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    cancel_event = threading.Event()
    active_job_lock = threading.Lock()
    active_job_id: dict[str, str | None] = {"id": None}

    def _cmd_reader() -> None:
        try:
            for raw_line in cmd_stream:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Malformed command line from parent: %r", line)
                    continue
                cmd = msg.get("cmd")
                if cmd == "cancel":
                    target_id = msg.get("job_id")
                    with active_job_lock:
                        cur = active_job_id["id"]
                    if target_id is None or cur is None or cur == target_id:
                        cancel_event.set()
                elif cmd == "shutdown":
                    cancel_event.set()
                    work_q.put(None)
                    return
                else:
                    work_q.put(msg)
        except Exception:
            logger.exception("Command reader error")
        finally:
            cancel_event.set()
            work_q.put(None)

    reader_thread = threading.Thread(target=_cmd_reader, name="child-cmd-reader", daemon=True)
    reader_thread.start()

    send_event({"event": "ready", "pid": os.getpid(), "oom_score_adj": oom_adj})

    loaded_key: str | None = None
    loaded_adapter: BaseModelAdapter | None = None
    loaded_device: str = f"cuda:{cfg.cuda_device}"
    loaded_strategy: str = STRATEGY_GPU
    loaded_options: dict[str, Any] = {}

    try:
        while True:
            msg = work_q.get()
            if msg is None:
                break

            cmd = msg.get("cmd")
            if cmd == "load":
                model_key = str(msg["model_key"])
                job_id = msg.get("job_id")
                device = str(msg.get("device") or f"cuda:{cfg.cuda_device}")
                strategy = str(msg.get("strategy") or STRATEGY_GPU)
                options = dict(msg.get("options") or {})
                vram_limit_gb = msg.get("vram_limit_gb")
                if vram_limit_gb is None:
                    vram_limit_gb = cfg.vram_limit_gb

                adapter = get_adapter(model_key, registry=registry)
                if adapter is None:
                    send_event(
                        {
                            "event": "load_failed",
                            "job_id": job_id,
                            "model_key": model_key,
                            "error": f"Unknown model: {model_key}",
                            "error_code": None,
                        }
                    )
                    continue

                if (
                    loaded_key == model_key
                    and adapter.is_loaded()
                    and loaded_device == device
                    and loaded_strategy == strategy
                    and loaded_options == options
                ):
                    send_event(
                        {
                            "event": "loaded",
                            "job_id": job_id,
                            "model_key": model_key,
                            "strategy": strategy,
                            "options": options,
                            "cold_load_s": 0.0,
                        }
                    )
                    continue

                if loaded_adapter is not None:
                    loaded_adapter.unload()
                    loaded_adapter = None
                    loaded_key = None

                cancel_event.clear()
                with active_job_lock:
                    active_job_id["id"] = job_id

                send_event(
                    {
                        "event": "loading",
                        "job_id": job_id,
                        "model_key": model_key,
                        "strategy": strategy,
                    }
                )
                t0 = time.perf_counter()
                try:
                    if adapter.uses_cuda:
                        _apply_vram_limit(device, vram_limit_gb)
                    adapter.load(device=device, strategy=strategy, options=options)
                    cold_load_s = time.perf_counter() - t0
                    loaded_adapter = adapter
                    loaded_key = model_key
                    loaded_device = device
                    loaded_strategy = strategy
                    loaded_options = options
                    send_event(
                        {
                            "event": "loaded",
                            "job_id": job_id,
                            "model_key": model_key,
                            "strategy": strategy,
                            "options": options,
                            "cold_load_s": round(cold_load_s, 3),
                        }
                    )
                except Exception as exc:
                    logger.exception("Failed loading model %s", model_key)
                    err_code = "CUDA_OOM" if "out of memory" in str(exc).lower() else None
                    send_event(
                        {
                            "event": "load_failed",
                            "job_id": job_id,
                            "model_key": model_key,
                            "error": str(exc),
                            "error_code": err_code,
                        }
                    )
                finally:
                    with active_job_lock:
                        active_job_id["id"] = None

            elif cmd == "run":
                job_id = str(msg["job_id"])
                model_key = str(msg["model_key"])
                params = dict(msg.get("params") or {})
                output_path = Path(msg["output_path"])
                input_image_path = msg.get("input_image_path")

                if loaded_adapter is None or loaded_key != model_key or not loaded_adapter.is_loaded():
                    send_event(
                        {
                            "event": "failed",
                            "job_id": job_id,
                            "error": f"Model '{model_key}' is not loaded in worker",
                            "error_code": None,
                        }
                    )
                    continue

                cancel_event.clear()
                with active_job_lock:
                    active_job_id["id"] = job_id

                input_image: Image.Image | None = None
                try:
                    if input_image_path:
                        with Image.open(input_image_path) as im:
                            im.load()
                            input_image = im.copy()

                    torch_mod = None
                    if loaded_adapter.uses_cuda:
                        import torch

                        torch_mod = torch
                        if torch.cuda.is_available():
                            torch.cuda.reset_peak_memory_stats(torch.device(loaded_device))

                    def _progress(step: int, total: int, stage: str | None = None) -> None:
                        send_event(
                            {
                                "event": "progress",
                                "job_id": job_id,
                                "step": step,
                                "total_steps": total,
                                "stage": stage,
                            }
                        )

                    t_gen = time.perf_counter()
                    out_file, resolved_params = loaded_adapter.run(
                        params=params,
                        output_path=output_path,
                        image=input_image,
                        progress_cb=_progress,
                        cancel_event=cancel_event,
                    )
                    generation_s = time.perf_counter() - t_gen
                    if torch_mod is not None and torch_mod.cuda.is_available():
                        dev = torch_mod.device(loaded_device)
                        peak_bytes = torch_mod.cuda.max_memory_allocated(dev)
                        peak_reserved = torch_mod.cuda.max_memory_reserved(dev)
                    else:
                        peak_bytes = 0
                        peak_reserved = 0
                    peak_vram_gb = round(peak_bytes / (1024**3), 3)
                    peak_vram_reserved_gb = round(peak_reserved / (1024**3), 3)
                    peak_ram_gb = _peak_rss_gb()

                    send_event(
                        {
                            "event": "completed",
                            "job_id": job_id,
                            "generation_s": round(generation_s, 3),
                            "peak_vram_gb": peak_vram_gb,
                            "peak_vram_reserved_gb": peak_vram_reserved_gb,
                            "peak_ram_gb": peak_ram_gb,
                            "memory_strategy": loaded_strategy,
                            "resolved_params": resolved_params,
                            "output": {
                                "path": str(out_file.path),
                                "media_type": out_file.media_type,
                                "width": out_file.width,
                                "height": out_file.height,
                                "duration_s": out_file.duration_s,
                                "fps": out_file.fps,
                                "sample_rate": out_file.sample_rate,
                                "sidecar_extra": out_file.sidecar_extra,
                            },
                        }
                    )
                except JobCancelledError:
                    logger.info("Job %s cancelled inside worker", job_id)
                    if loaded_adapter.uses_cuda:
                        try:
                            import torch

                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                    send_event({"event": "cancelled", "job_id": job_id})
                except Exception as exc:
                    logger.exception("Job %s failed inside worker", job_id)
                    if loaded_adapter.uses_cuda:
                        try:
                            import torch

                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                    err_code = "CUDA_OOM" if "out of memory" in str(exc).lower() else None
                    send_event(
                        {
                            "event": "failed",
                            "job_id": job_id,
                            "error": str(exc),
                            "error_code": err_code,
                        }
                    )
                finally:
                    input_image = None
                    with active_job_lock:
                        active_job_id["id"] = None
    finally:
        if loaded_adapter is not None:
            try:
                loaded_adapter.unload()
            except Exception:
                pass
        try:
            evt_stream.close()
        except Exception:
            pass
        try:
            cmd_stream.close()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
