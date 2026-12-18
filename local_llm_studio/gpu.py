from __future__ import annotations

import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from huggingface_hub import constants as hf_constants

from .config import Settings, settings


def get_hf_cache_dir() -> Path:
    return Path(hf_constants.HF_HUB_CACHE)


def get_disk_status(cfg: Settings | None = None) -> dict[str, float]:
    active_cfg = cfg or settings
    cache_dir = get_hf_cache_dir()
    probe = cache_dir if cache_dir.exists() else Path.home()
    usage = shutil.disk_usage(probe)
    gib = 1024**3
    return {
        "total_gb": round(usage.total / gib, 2),
        "used_gb": round(usage.used / gib, 2),
        "free_gb": round(usage.free / gib, 2),
        "min_free_gb": active_cfg.min_free_gb,
    }


def read_mem_available_gb(meminfo_path: Path = Path("/proc/meminfo")) -> float | None:
    """Return MemAvailable in GiB from /proc/meminfo (or None if unavailable)."""
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    kb = float(parts[1])
                    return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        return None
    return None


def read_mem_total_gb(meminfo_path: Path = Path("/proc/meminfo")) -> float | None:
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    kb = float(parts[1])
                    return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        return None
    return None


def _parse_mib(text: str | None) -> float:
    if not text:
        return 0.0
    parts = text.strip().split()
    try:
        val = float(parts[0])
    except (ValueError, IndexError):
        return 0.0
    unit = parts[1].lower() if len(parts) > 1 else "mib"
    if unit.startswith("g"):
        return val * 1024.0
    if unit.startswith("k"):
        return val / 1024.0
    return val


def _process_label(pid: int, fallback: str) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        if raw:
            parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
            if parts:
                first = parts[0].split()[0]
                exe = Path(first).name
                if exe in ("python", "python3") and len(parts) > 1:
                    return f"{exe} {Path(parts[1]).name}"
                return exe
    except OSError:
        pass
    first_fb = fallback.split()[0] if fallback else ""
    return Path(first_fb).name if first_fb else f"pid:{pid}"


def list_physical_gpus() -> list[dict[str, str]]:
    """List NVIDIA GPUs sorted by PCI bus ID (matching CUDA_DEVICE_ORDER=PCI_BUS_ID)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return []

    gpus: list[dict[str, str]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            gpus.append(
                {
                    "index": parts[0],
                    "uuid": parts[1],
                    "pci_bus_id": parts[2],
                    "name": parts[3],
                }
            )
    gpus.sort(key=lambda g: g["pci_bus_id"].lower())
    return gpus


def resolve_target_gpu_uuid(
    cuda_device: int = 0,
    cuda_visible_devices: str | None = None,
    gpus: list[dict[str, str]] | None = None,
) -> tuple[str | None, str | None]:
    """Resolve the physical GPU UUID that matches CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES + LLS_CUDA_DEVICE.

    Returns (uuid, error_message).
    """
    all_gpus = list_physical_gpus() if gpus is None else gpus
    if not all_gpus:
        return None, None

    vis_raw = os.environ.get("CUDA_VISIBLE_DEVICES") if cuda_visible_devices is None else cuda_visible_devices
    if vis_raw is not None and vis_raw.strip() != "":
        tokens = [t.strip() for t in vis_raw.split(",") if t.strip()]
        if tokens == ["-1"] or tokens == ["NoDevFiles"]:
            return None, "CUDA_VISIBLE_DEVICES hides all GPUs"
        visible: list[dict[str, str]] = []
        for tok in tokens:
            if tok.startswith("GPU-") or tok.startswith("MIG-"):
                matched = [g for g in all_gpus if g["uuid"] == tok or g["uuid"].startswith(tok)]
                if matched:
                    visible.append(matched[0])
            elif tok.isdigit():
                idx = int(tok)
                if 0 <= idx < len(all_gpus):
                    visible.append(all_gpus[idx])
    else:
        visible = all_gpus

    if not visible:
        return None, "No visible NVIDIA GPUs match CUDA_VISIBLE_DEVICES"
    if cuda_device < 0 or cuda_device >= len(visible):
        return (
            None,
            f"LLS_CUDA_DEVICE={cuda_device} is out of range for {len(visible)} visible GPU(s)",
        )
    return visible[cuda_device]["uuid"], None


def get_gpu_status(
    worker_pid: int | None = None,
    cfg: Settings | None = None,
) -> dict[str, Any]:
    """Query GPU memory and per-process VRAM via nvidia-smi on the exact physical GPU the child uses.

    Never initializes CUDA. Gracefully reports available=False if nvidia-smi is missing.
    """
    active_cfg = cfg or settings
    my_pid = os.getpid()
    owned_pids = {my_pid}
    if worker_pid is not None:
        owned_pids.add(worker_pid)

    target_uuid, uuid_err = resolve_target_gpu_uuid(cuda_device=active_cfg.cuda_device)

    result: dict[str, Any] = {
        "available": False,
        "nvidia_smi_available": True,
        "name": "Unknown GPU",
        "uuid": target_uuid,
        "cuda_device": active_cfg.cuda_device,
        "used_mib": 0.0,
        "free_mib": 0.0,
        "total_mib": 0.0,
        "used_gb": 0.0,
        "free_gb": 0.0,
        "total_gb": 0.0,
        "vram_limit_gb": active_cfg.vram_limit_gb,
        "my_pid": my_pid,
        "worker_pid": worker_pid,
        "my_vram_mib": 0.0,
        "processes": [],
        "ram_available_gb": read_mem_available_gb(),
        "ram_total_gb": read_mem_total_gb(),
        "error": uuid_err,
    }
    if uuid_err:
        return result

    cmd = ["nvidia-smi", "-q", "-x"]
    if target_uuid:
        cmd = ["nvidia-smi", "-i", target_uuid, "-q", "-x"]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        root = ET.fromstring(proc.stdout)
        gpu = root.find("gpu")
        if gpu is None:
            result["error"] = "No GPU found in nvidia-smi output"
            return result

        result["available"] = True
        name_el = gpu.find("product_name")
        if name_el is not None and name_el.text:
            result["name"] = name_el.text.strip()
        uuid_el = gpu.find("uuid")
        if uuid_el is not None and uuid_el.text:
            result["uuid"] = uuid_el.text.strip()

        fb = gpu.find("fb_memory_usage")
        if fb is not None:
            total_mib = _parse_mib(fb.findtext("total"))
            used_mib = _parse_mib(fb.findtext("used"))
            free_mib = _parse_mib(fb.findtext("free"))
            result["total_mib"] = round(total_mib, 1)
            result["used_mib"] = round(used_mib, 1)
            result["free_mib"] = round(free_mib, 1)
            result["total_gb"] = round(total_mib / 1024.0, 2)
            result["used_gb"] = round(used_mib / 1024.0, 2)
            result["free_gb"] = round(free_mib / 1024.0, 2)

        procs: list[dict[str, Any]] = []
        procs_el = gpu.find("processes")
        if procs_el is not None:
            for p in procs_el.findall("process_info"):
                pid_txt = p.findtext("pid") or "0"
                try:
                    pid = int(pid_txt.strip())
                except ValueError:
                    pid = 0
                raw_name = (p.findtext("process_name") or "").strip()
                ptype = (p.findtext("type") or "").strip()
                mem_mib = round(_parse_mib(p.findtext("used_memory")), 1)
                if pid in owned_pids:
                    result["my_vram_mib"] = round(result["my_vram_mib"] + mem_mib, 1)
                procs.append(
                    {
                        "pid": pid,
                        "name": _process_label(pid, raw_name),
                        "raw_name": raw_name,
                        "type": ptype,
                        "used_mib": mem_mib,
                        "is_self": pid in owned_pids,
                    }
                )
        procs.sort(key=lambda x: x["used_mib"], reverse=True)
        result["processes"] = procs
        return result
    except FileNotFoundError:
        result["nvidia_smi_available"] = False
        result["error"] = "nvidia-smi not found"
        return result
    except Exception as exc:
        result["error"] = str(exc)
        return result
