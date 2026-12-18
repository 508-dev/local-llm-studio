from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VALID_OFFLOAD_MODES = ("auto", "gpu", "model", "sequential")
VALID_QWEN_TE_MODES = ("auto", "bf16", "int8", "nf4")


def _env_str(env: Mapping[str, str], name: str, default: str) -> str:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _env_opt_float(env: Mapping[str, str], name: str) -> float | None:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return None
    return float(raw)


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_bool(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_csv(env: Mapping[str, str], name: str) -> tuple[str, ...]:
    raw = env.get(name)
    if not raw:
        return ()
    items = [part.strip().rstrip("/") for part in raw.split(",") if part.strip()]
    return tuple(items)


def default_data_dir(env: Mapping[str, str]) -> Path:
    explicit = env.get("LLS_DATA_DIR")
    if explicit and explicit.strip():
        return Path(explicit.strip()).expanduser()
    xdg = env.get("XDG_DATA_HOME")
    if xdg and xdg.strip():
        return Path(xdg.strip()).expanduser() / "local-llm-studio"
    return Path.home() / ".local" / "share" / "local-llm-studio"


def model_key_to_env_suffix(model_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", model_key).strip("_").upper()


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    data_dir: Path
    static_dir: Path
    idle_unload_s: int
    min_free_gb: float
    cuda_device: int
    offload_mode: str
    vram_reserve_gb: float
    ram_reserve_gb: float
    qwen_text_encoder: str
    vram_limit_gb: float | None
    min_vram_override_gb: float | None
    llamacpp_router_urls: tuple[str, ...]
    ollama_url: str | None
    auth_token: str | None
    max_upload_mb: int
    max_image_pixels: int
    enable_fake_model: bool
    model_offload_overrides: Mapping[str, str]

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def offload_for_model(self, model_key: str) -> str:
        suffix = model_key_to_env_suffix(model_key)
        override = self.model_offload_overrides.get(suffix)
        if override:
            return override
        return self.offload_mode

    def is_loopback_host(self) -> bool:
        return self.host.lower() in ("127.0.0.1", "localhost", "::1")


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    src = os.environ if env is None else env

    offload_mode = _env_str(src, "LLS_OFFLOAD", "auto").lower()
    if offload_mode not in VALID_OFFLOAD_MODES:
        raise ValueError(f"Invalid LLS_OFFLOAD={offload_mode!r}; expected one of {VALID_OFFLOAD_MODES}")

    qwen_te = _env_str(src, "LLS_QWEN_TEXT_ENCODER", "auto").lower()
    if qwen_te not in VALID_QWEN_TE_MODES:
        raise ValueError(
            f"Invalid LLS_QWEN_TEXT_ENCODER={qwen_te!r}; expected one of {VALID_QWEN_TE_MODES}"
        )

    overrides: dict[str, str] = {}
    prefix = "LLS_OFFLOAD_"
    for k, v in src.items():
        if k.startswith(prefix) and v and v.strip():
            mode = v.strip().lower()
            if mode not in VALID_OFFLOAD_MODES:
                raise ValueError(f"Invalid {k}={mode!r}; expected one of {VALID_OFFLOAD_MODES}")
            overrides[k[len(prefix) :].upper()] = mode

    ollama_raw = _env_str(src, "LLS_OLLAMA_URL", "")
    auth_raw = src.get("LLS_AUTH_TOKEN")
    auth_token = auth_raw.strip() if auth_raw and auth_raw.strip() else None

    return Settings(
        host=_env_str(src, "LLS_HOST", "127.0.0.1"),
        port=_env_int(src, "LLS_PORT", 7861),
        data_dir=default_data_dir(src),
        static_dir=PROJECT_ROOT / "static",
        idle_unload_s=max(0, _env_int(src, "LLS_IDLE_UNLOAD_S", 300)),
        min_free_gb=max(0.0, _env_float(src, "LLS_MIN_FREE_GB", 20.0)),
        cuda_device=max(0, _env_int(src, "LLS_CUDA_DEVICE", 0)),
        offload_mode=offload_mode,
        vram_reserve_gb=max(0.0, _env_float(src, "LLS_VRAM_RESERVE_GB", 1.0)),
        ram_reserve_gb=max(0.0, _env_float(src, "LLS_RAM_RESERVE_GB", 4.0)),
        qwen_text_encoder=qwen_te,
        vram_limit_gb=_env_opt_float(src, "LLS_VRAM_LIMIT_GB"),
        min_vram_override_gb=_env_opt_float(src, "LLS_MIN_VRAM_GB"),
        llamacpp_router_urls=_env_csv(src, "LLS_LLAMACPP_ROUTER_URLS"),
        ollama_url=ollama_raw.rstrip("/") if ollama_raw else None,
        auth_token=auth_token,
        max_upload_mb=max(1, _env_int(src, "LLS_MAX_UPLOAD_MB", 20)),
        max_image_pixels=max(65536, _env_int(src, "LLS_MAX_IMAGE_PIXELS", 16_777_216)),
        enable_fake_model=_env_bool(src, "LLS_ENABLE_FAKE_MODEL", False),
        model_offload_overrides=overrides,
    )


settings = load_settings()
