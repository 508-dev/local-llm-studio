from __future__ import annotations

from pathlib import Path

import pytest

from local_llm_studio.config import load_settings, model_key_to_env_suffix


def test_defaults(tmp_path: Path):
    cfg = load_settings({"HOME": str(tmp_path), "XDG_DATA_HOME": str(tmp_path / "xdg")})
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 7861
    assert cfg.data_dir == tmp_path / "xdg" / "local-llm-studio"
    assert cfg.outputs_dir == cfg.data_dir / "outputs"
    assert cfg.idle_unload_s == 300
    assert cfg.cuda_device == 0
    assert cfg.offload_mode == "auto"
    assert cfg.vram_reserve_gb == 1.0
    assert cfg.ram_reserve_gb == 4.0
    assert cfg.qwen_text_encoder == "auto"
    assert cfg.vram_limit_gb is None
    assert cfg.llamacpp_router_urls == ()
    assert cfg.ollama_url is None
    assert cfg.auth_token is None
    assert cfg.max_upload_mb == 20
    assert cfg.enable_fake_model is False
    assert cfg.is_loopback_host() is True


def test_overrides_and_per_model_offload(tmp_path: Path):
    cfg = load_settings(
        {
            "LLS_HOST": "0.0.0.0",
            "LLS_PORT": "9001",
            "LLS_DATA_DIR": str(tmp_path / "custom"),
            "LLS_IDLE_UNLOAD_S": "120",
            "LLS_CUDA_DEVICE": "1",
            "LLS_OFFLOAD": "model",
            "LLS_OFFLOAD_QWEN_IMAGE_2_1_TURBO": "sequential",
            "LLS_VRAM_RESERVE_GB": "1.5",
            "LLS_RAM_RESERVE_GB": "6.0",
            "LLS_QWEN_TEXT_ENCODER": "nf4",
            "LLS_VRAM_LIMIT_GB": "16",
            "LLS_LLAMACPP_ROUTER_URLS": "http://127.0.0.1:8090/, http://127.0.0.1:8091",
            "LLS_OLLAMA_URL": "http://127.0.0.1:11434/",
            "LLS_AUTH_TOKEN": "secret-token",
            "LLS_MAX_UPLOAD_MB": "10",
            "LLS_MAX_IMAGE_PIXELS": "4000000",
            "LLS_ENABLE_FAKE_MODEL": "1",
        }
    )
    assert cfg.host == "0.0.0.0"
    assert cfg.is_loopback_host() is False
    assert cfg.port == 9001
    assert cfg.data_dir == tmp_path / "custom"
    assert cfg.cuda_device == 1
    assert cfg.offload_mode == "model"
    assert cfg.offload_for_model("qwen-image-2.1-turbo") == "sequential"
    assert cfg.offload_for_model("dreamlite") == "model"
    assert cfg.vram_reserve_gb == 1.5
    assert cfg.ram_reserve_gb == 6.0
    assert cfg.qwen_text_encoder == "nf4"
    assert cfg.vram_limit_gb == 16.0
    assert cfg.llamacpp_router_urls == ("http://127.0.0.1:8090", "http://127.0.0.1:8091")
    assert cfg.ollama_url == "http://127.0.0.1:11434"
    assert cfg.auth_token == "secret-token"
    assert cfg.max_upload_bytes == 10 * 1024 * 1024
    assert cfg.max_image_pixels == 4_000_000
    assert cfg.enable_fake_model is True


def test_invalid_modes_raise():
    with pytest.raises(ValueError, match="LLS_OFFLOAD"):
        load_settings({"LLS_OFFLOAD": "bogus"})
    with pytest.raises(ValueError, match="LLS_QWEN_TEXT_ENCODER"):
        load_settings({"LLS_QWEN_TEXT_ENCODER": "fp8"})
    with pytest.raises(ValueError, match="LLS_OFFLOAD_DREAMLITE"):
        load_settings({"LLS_OFFLOAD_DREAMLITE": "nope"})


def test_model_key_env_suffix():
    assert model_key_to_env_suffix("qwen-image-2.1-turbo") == "QWEN_IMAGE_2_1_TURBO"
    assert model_key_to_env_suffix("flux-3-klein") == "FLUX_3_KLEIN"
