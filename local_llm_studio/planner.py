from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Normalized strategy labels stored in sidecars and passed to adapters
STRATEGY_GPU = "gpu"
STRATEGY_MODEL_OFFLOAD = "model_offload"
STRATEGY_SEQ_OFFLOAD = "sequential_offload"


@dataclass(frozen=True)
class MemoryProfile:
    """Measured VRAM and host RAM requirements per execution strategy."""

    gpu_vram_gb: float
    model_offload_vram_gb: float
    model_offload_ram_gb: float
    seq_offload_vram_gb: float
    seq_offload_ram_gb: float
    supports_model_offload: bool = True
    supports_seq_offload: bool = True


@dataclass(frozen=True)
class StrategyPlan:
    ok: bool
    strategy: str | None  # gpu | model_offload | sequential_offload | None
    label: str  # Short UI display label
    reason: str  # Actionable explanation when ok=False or note when offloaded
    required_vram_gb: float
    required_ram_gb: float
    usable_vram_gb: float | None
    usable_ram_gb: float | None
    text_encoder_precision: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "strategy": self.strategy,
            "label": self.label,
            "reason": self.reason,
            "required_vram_gb": round(self.required_vram_gb, 2),
            "required_ram_gb": round(self.required_ram_gb, 2),
            "usable_vram_gb": round(self.usable_vram_gb, 2) if self.usable_vram_gb is not None else None,
            "usable_ram_gb": round(self.usable_ram_gb, 2) if self.usable_ram_gb is not None else None,
            "text_encoder_precision": self.text_encoder_precision,
        }


def plan_qwen_text_encoder(requested: str, usable_vram_gb: float | None) -> str:
    """Select Qwen-Image 2.1 text encoder precision: bf16 on >=36 GB usable VRAM, else nf4."""
    req = (requested or "auto").lower()
    if req in ("bf16", "int8", "nf4"):
        return req
    # bf16 transformer (14.2) + bf16 text encoder (17.5) + VAE + decode headroom ≈ 36+ GB
    if usable_vram_gb is not None and usable_vram_gb >= 36.0:
        return "bf16"
    return "nf4"


def format_vram_holders(gpu_info: dict[str, Any] | None) -> str:
    if not gpu_info:
        return ""
    holders = [
        f"{p['name']} (PID {p['pid']}, {int(round(p['used_mib']))} MiB)"
        for p in gpu_info.get("processes", [])[:4]
        if p.get("used_mib", 0) >= 100
    ]
    return ", ".join(holders)


def plan_strategy(
    *,
    model_name: str,
    profile: MemoryProfile,
    free_vram_gb: float | None,
    avail_ram_gb: float | None,
    vram_reserve_gb: float = 1.0,
    ram_reserve_gb: float = 4.0,
    requested_mode: str = "auto",
    vram_limit_gb: float | None = None,
    min_vram_override_gb: float | None = None,
    gpu_info: dict[str, Any] | None = None,
    llm_servers: list[dict[str, Any]] | None = None,
    qwen_te_mode: str | None = None,
) -> StrategyPlan:
    """Choose gpu, model_offload, or sequential_offload based on real free VRAM and MemAvailable."""
    mode = (requested_mode or "auto").lower()

    effective_free_vram: float | None
    if free_vram_gb is None:
        effective_free_vram = vram_limit_gb
    elif vram_limit_gb is not None:
        effective_free_vram = min(free_vram_gb, vram_limit_gb)
    else:
        effective_free_vram = free_vram_gb

    usable_vram = (
        max(0.0, effective_free_vram - vram_reserve_gb) if effective_free_vram is not None else None
    )
    usable_ram = max(0.0, avail_ram_gb - ram_reserve_gb) if avail_ram_gb is not None else None

    te_precision = plan_qwen_text_encoder(qwen_te_mode, usable_vram) if qwen_te_mode is not None else None

    gpu_req = profile.gpu_vram_gb
    if min_vram_override_gb is not None:
        gpu_req = max(gpu_req, min_vram_override_gb)
    if te_precision == "bf16":
        gpu_req = max(gpu_req, 36.0)
    elif te_precision == "int8":
        gpu_req = max(gpu_req, 26.5)

    # If nvidia-smi is unavailable and no limit was set, allow requested/gpu strategy to run and let torch decide
    if usable_vram is None:
        chosen = {
            "gpu": STRATEGY_GPU,
            "model": STRATEGY_MODEL_OFFLOAD,
            "sequential": STRATEGY_SEQ_OFFLOAD,
            "auto": STRATEGY_GPU,
        }.get(mode, STRATEGY_GPU)
        label = {
            STRATEGY_GPU: "GPU",
            STRATEGY_MODEL_OFFLOAD: "offload: slower",
            STRATEGY_SEQ_OFFLOAD: "seq offload: very slow",
        }[chosen]
        return StrategyPlan(
            ok=True,
            strategy=chosen,
            label=label,
            reason="GPU VRAM telemetry unavailable (nvidia-smi missing); proceeding optimistically.",
            required_vram_gb=gpu_req,
            required_ram_gb=0.0,
            usable_vram_gb=None,
            usable_ram_gb=usable_ram,
            text_encoder_precision=te_precision,
        )

    def _fits_vram(req_gb: float) -> bool:
        return usable_vram >= req_gb

    def _fits_ram(req_gb: float) -> bool:
        return usable_ram is None or usable_ram >= req_gb

    def _fail(req_vram: float, req_ram: float, summary: str) -> StrategyPlan:
        parts = [f"Cannot load {model_name}: {summary}"]
        holders = format_vram_holders(gpu_info)
        if holders:
            parts.append(f"VRAM held by: {holders}.")
        loaded_srvs = [
            f"{s['label']} ({', '.join(s['loaded'])})"
            for s in (llm_servers or [])
            if s.get("any_loaded")
        ]
        if loaded_srvs:
            parts.append(f"Active LLM server(s): {', '.join(loaded_srvs)}.")
        hints = []
        if loaded_srvs:
            hints.append("unload models on the LLM server(s)")
        if mode == "gpu":
            hints.append("set LLS_OFFLOAD=auto (or model/sequential) to enable CPU offload")
        elif req_ram > 0 and usable_ram is not None and usable_ram < req_ram:
            hints.append("free host RAM (close memory-heavy apps or sleeping LLMs)")
        else:
            hints.append("free GPU VRAM and retry")
        parts.append("Try: " + "; ".join(hints) + ".")
        return StrategyPlan(
            ok=False,
            strategy=None,
            label="insufficient memory",
            reason=" ".join(parts),
            required_vram_gb=req_vram,
            required_ram_gb=req_ram,
            usable_vram_gb=usable_vram,
            usable_ram_gb=usable_ram,
            text_encoder_precision=te_precision,
        )

    if mode == "gpu":
        if _fits_vram(gpu_req):
            return StrategyPlan(
                ok=True,
                strategy=STRATEGY_GPU,
                label="GPU",
                reason="Full pipeline resident on GPU.",
                required_vram_gb=gpu_req,
                required_ram_gb=0.0,
                usable_vram_gb=usable_vram,
                usable_ram_gb=usable_ram,
                text_encoder_precision=te_precision,
            )
        return _fail(
            gpu_req,
            0.0,
            f"forced GPU mode needs ~{gpu_req:.1f} GB usable VRAM, only {usable_vram:.1f} GB usable "
            f"({effective_free_vram:.1f} GB free minus {vram_reserve_gb:.1f} GB reserve).",
        )

    if mode == "model":
        if not profile.supports_model_offload:
            return _fail(
                profile.model_offload_vram_gb,
                profile.model_offload_ram_gb,
                "this model does not support model CPU offload.",
            )
        if _fits_vram(profile.model_offload_vram_gb) and _fits_ram(profile.model_offload_ram_gb):
            return StrategyPlan(
                ok=True,
                strategy=STRATEGY_MODEL_OFFLOAD,
                label="offload: slower",
                reason="Model-level CPU offload enabled.",
                required_vram_gb=profile.model_offload_vram_gb,
                required_ram_gb=profile.model_offload_ram_gb,
                usable_vram_gb=usable_vram,
                usable_ram_gb=usable_ram,
                text_encoder_precision=te_precision,
            )
        return _fail(
            profile.model_offload_vram_gb,
            profile.model_offload_ram_gb,
            f"model CPU offload needs ~{profile.model_offload_vram_gb:.1f} GB usable VRAM and "
            f"~{profile.model_offload_ram_gb:.1f} GB usable RAM; have {usable_vram:.1f} GB VRAM and "
            f"{usable_ram if usable_ram is not None else 0.0:.1f} GB RAM.",
        )

    if mode == "sequential":
        if not profile.supports_seq_offload:
            return _fail(
                profile.seq_offload_vram_gb,
                profile.seq_offload_ram_gb,
                "this model does not support sequential CPU offload.",
            )
        if _fits_vram(profile.seq_offload_vram_gb) and _fits_ram(profile.seq_offload_ram_gb):
            return StrategyPlan(
                ok=True,
                strategy=STRATEGY_SEQ_OFFLOAD,
                label="seq offload: very slow",
                reason="Sequential layer-by-layer CPU offload enabled.",
                required_vram_gb=profile.seq_offload_vram_gb,
                required_ram_gb=profile.seq_offload_ram_gb,
                usable_vram_gb=usable_vram,
                usable_ram_gb=usable_ram,
                text_encoder_precision=te_precision,
            )
        return _fail(
            profile.seq_offload_vram_gb,
            profile.seq_offload_ram_gb,
            f"sequential offload needs ~{profile.seq_offload_vram_gb:.1f} GB usable VRAM and "
            f"~{profile.seq_offload_ram_gb:.1f} GB usable RAM; have {usable_vram:.1f} GB VRAM and "
            f"{usable_ram if usable_ram is not None else 0.0:.1f} GB RAM.",
        )

    # mode == "auto": pick fastest strategy that fits both VRAM and host RAM
    if _fits_vram(gpu_req):
        return StrategyPlan(
            ok=True,
            strategy=STRATEGY_GPU,
            label="GPU",
            reason="Fits entirely on GPU.",
            required_vram_gb=gpu_req,
            required_ram_gb=0.0,
            usable_vram_gb=usable_vram,
            usable_ram_gb=usable_ram,
            text_encoder_precision=te_precision,
        )

    if (
        min_vram_override_gb is None
        and profile.supports_model_offload
        and _fits_vram(profile.model_offload_vram_gb)
        and _fits_ram(profile.model_offload_ram_gb)
    ):
        return StrategyPlan(
            ok=True,
            strategy=STRATEGY_MODEL_OFFLOAD,
            label="offload: slower",
            reason=(
                f"Full GPU needs ~{gpu_req:.1f} GB usable VRAM ({usable_vram:.1f} GB available); "
                "using model CPU offload."
            ),
            required_vram_gb=profile.model_offload_vram_gb,
            required_ram_gb=profile.model_offload_ram_gb,
            usable_vram_gb=usable_vram,
            usable_ram_gb=usable_ram,
            text_encoder_precision=te_precision,
        )

    if (
        min_vram_override_gb is None
        and profile.supports_seq_offload
        and _fits_vram(profile.seq_offload_vram_gb)
        and _fits_ram(profile.seq_offload_ram_gb)
    ):
        return StrategyPlan(
            ok=True,
            strategy=STRATEGY_SEQ_OFFLOAD,
            label="seq offload: very slow",
            reason=(
                f"GPU/model offload require more VRAM ({usable_vram:.1f} GB usable); "
                "falling back to sequential CPU offload."
            ),
            required_vram_gb=profile.seq_offload_vram_gb,
            required_ram_gb=profile.seq_offload_ram_gb,
            usable_vram_gb=usable_vram,
            usable_ram_gb=usable_ram,
            text_encoder_precision=te_precision,
        )

    ram_note = (
        f", usable host RAM {usable_ram:.1f} GB (offload needs ~{profile.model_offload_ram_gb:.1f} GB)"
        if usable_ram is not None
        else ""
    )
    return _fail(
        gpu_req,
        profile.model_offload_ram_gb,
        f"no memory strategy fits — usable VRAM is {usable_vram:.1f} GB "
        f"(GPU needs ~{gpu_req:.1f} GB, model offload ~{profile.model_offload_vram_gb:.1f} GB, "
        f"sequential offload ~{profile.seq_offload_vram_gb:.1f} GB){ram_note}.",
    )
