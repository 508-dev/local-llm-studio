from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings, settings

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def ensure_outputs_dir(cfg: Settings | None = None) -> Path:
    out_dir = (cfg or settings).outputs_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def allocate_output_paths(
    job_id: str,
    ext: str,
    cfg: Settings | None = None,
) -> tuple[str, Path, Path]:
    """Return (date_str, media_path, sidecar_json_path)."""
    date_str = datetime.now().strftime("%Y-%m-%d")
    day_dir = ensure_outputs_dir(cfg) / date_str
    day_dir.mkdir(parents=True, exist_ok=True)
    ext = ext.lstrip(".")
    media_path = day_dir / f"{job_id}.{ext}"
    sidecar_path = day_dir / f"{job_id}.json"
    return date_str, media_path, sidecar_path


def write_sidecar(sidecar_path: Path, record: dict[str, Any]) -> None:
    tmp = sidecar_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(sidecar_path)


def sanitize_record_for_api(record: dict[str, Any]) -> dict[str, Any]:
    """Ensure absolute filesystem paths are never exposed in API responses."""
    cleaned = dict(record)
    out = cleaned.get("output")
    if isinstance(out, dict) and "abs_path" in out:
        out_copy = dict(out)
        out_copy.pop("abs_path", None)
        cleaned["output"] = out_copy
    return cleaned


def build_sidecar_record(
    *,
    job_id: str,
    date_str: str,
    media_path: Path,
    model_key: str,
    model_name: str,
    modality: str,
    task: str,
    params: dict[str, Any],
    cold_load_s: float,
    generation_s: float,
    peak_vram_gb: float,
    media_type: str,
    width: int | None = None,
    height: int | None = None,
    duration_s: float | None = None,
    fps: int | None = None,
    sample_rate: int | None = None,
    has_input_image: bool = False,
    memory_strategy: str | None = None,
    peak_ram_gb: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    filename = media_path.name
    size_bytes = media_path.stat().st_size if media_path.exists() else 0
    rec: dict[str, Any] = {
        "job_id": job_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "date": date_str,
        "model_key": model_key,
        "model_name": model_name,
        "modality": modality,
        "task": task,
        "has_input_image": has_input_image,
        "memory_strategy": memory_strategy,
        "params": params,
        "timings": {
            "cold_load_s": round(cold_load_s, 3),
            "generation_s": round(generation_s, 3),
        },
        "peak_vram_gb": round(peak_vram_gb, 3),
        "peak_ram_gb": round(peak_ram_gb, 3) if peak_ram_gb is not None else None,
        "output": {
            "filename": filename,
            "rel_path": f"{date_str}/{filename}",
            "url": f"/api/outputs/{date_str}/{filename}",
            "media_type": media_type,
            "width": width,
            "height": height,
            "duration_s": round(duration_s, 3) if duration_s is not None else None,
            "fps": fps,
            "sample_rate": sample_rate,
            "size_bytes": size_bytes,
        },
    }
    if extra:
        rec.update(extra)
    return rec


def list_gallery(
    modality: str | None = None,
    limit: int = 200,
    cfg: Settings | None = None,
) -> list[dict[str, Any]]:
    root = ensure_outputs_dir(cfg)
    items: list[dict[str, Any]] = []
    for json_path in root.glob("*/*.json"):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if modality and modality != "all" and data.get("modality") != modality:
            continue
        rel = data.get("output", {}).get("rel_path")
        if rel and not (root / rel).exists():
            continue
        items.append(sanitize_record_for_api(data))
    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return items[:limit]


def get_gallery_item(job_id: str, cfg: Settings | None = None) -> dict[str, Any] | None:
    if not _SAFE_NAME_RE.match(job_id):
        return None
    root = ensure_outputs_dir(cfg)
    for json_path in root.glob(f"*/{job_id}.json"):
        try:
            return sanitize_record_for_api(json.loads(json_path.read_text(encoding="utf-8")))
        except Exception:
            return None
    return None


def delete_gallery_item(job_id: str, cfg: Settings | None = None) -> bool:
    if not _SAFE_NAME_RE.match(job_id):
        return False
    root = ensure_outputs_dir(cfg)
    found = False
    for json_path in root.glob(f"*/{job_id}.json"):
        found = True
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            rel = data.get("output", {}).get("rel_path")
            if rel:
                media = (root / rel).resolve()
                if media.is_relative_to(root.resolve()) and media.exists():
                    media.unlink()
        except Exception:
            pass
        try:
            json_path.unlink()
        except OSError:
            pass
    return found


def resolve_output_file(
    date_str: str,
    filename: str,
    cfg: Settings | None = None,
) -> Path | None:
    if not _DATE_RE.match(date_str) or not _SAFE_NAME_RE.match(filename):
        return None
    if ".." in filename or "/" in filename or "\\" in filename:
        return None
    root = ensure_outputs_dir(cfg).resolve()
    candidate = (root / date_str / filename).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        return None
    return candidate
