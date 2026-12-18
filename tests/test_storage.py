from __future__ import annotations

from pathlib import Path

from local_llm_studio.config import load_settings
from local_llm_studio.storage import (
    allocate_output_paths,
    build_sidecar_record,
    delete_gallery_item,
    list_gallery,
    resolve_output_file,
    sanitize_record_for_api,
    write_sidecar,
)


def test_storage_lifecycle_and_no_abs_path(tmp_path: Path):
    cfg = load_settings({"LLS_DATA_DIR": str(tmp_path / "data")})
    date_str, media_path, sidecar_path = allocate_output_paths("abc123", "png", cfg=cfg)
    media_path.write_bytes(b"fakepng")

    rec = build_sidecar_record(
        job_id="abc123",
        date_str=date_str,
        media_path=media_path,
        model_key="fake-test",
        model_name="Fake Test",
        modality="image",
        task="text-to-image",
        params={"prompt": "test", "seed": 42},
        cold_load_s=0.1,
        generation_s=0.2,
        peak_vram_gb=0.0,
        media_type="image/png",
        width=64,
        height=64,
        memory_strategy="cpu",
        peak_ram_gb=0.15,
    )
    assert "abs_path" not in rec["output"]
    write_sidecar(sidecar_path, rec)

    # Legacy sidecar containing abs_path must be stripped on read
    legacy = dict(rec)
    legacy["output"] = dict(rec["output"], abs_path="/secret/local/path/abc123.png")
    sanitized = sanitize_record_for_api(legacy)
    assert "abs_path" not in sanitized["output"]

    items = list_gallery(cfg=cfg)
    assert len(items) == 1
    assert items[0]["job_id"] == "abc123"
    assert "abs_path" not in items[0]["output"]

    resolved = resolve_output_file(date_str, "abc123.png", cfg=cfg)
    assert resolved == media_path.resolve()

    assert delete_gallery_item("abc123", cfg=cfg) is True
    assert not media_path.exists()
    assert not sidecar_path.exists()
    assert list_gallery(cfg=cfg) == []


def test_path_traversal_blocked(tmp_path: Path):
    cfg = load_settings({"LLS_DATA_DIR": str(tmp_path / "data")})
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    assert resolve_output_file("2026-01-01", "../../secret.txt", cfg=cfg) is None
    assert resolve_output_file("../..", "secret.txt", cfg=cfg) is None
    assert resolve_output_file("2026-01-01", "..", cfg=cfg) is None
    assert resolve_output_file("not-a-date", "file.png", cfg=cfg) is None
    assert delete_gallery_item("../secret", cfg=cfg) is False
    assert secret.exists()
