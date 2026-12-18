from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..planner import STRATEGY_GPU, STRATEGY_MODEL_OFFLOAD, STRATEGY_SEQ_OFFLOAD, MemoryProfile
from .base import (
    BaseModelAdapter,
    JobCancelledError,
    OutputFile,
    ParamSpec,
    ProgressCallback,
    RepoDownloadSpec,
    make_step_callback,
    resolve_local_snapshot,
    resolve_seed,
)

logger = logging.getLogger(__name__)

QWEN_IMAGE_REPO = "Qwen/Qwen-Image-2.1-Turbo"
# Measured non-tiled VAE decode activation delta at 1024x1024 (26.14 - 20.43 = 5.71 GiB), scaled by pixel count.
NON_TILED_DECODE_COST_1024_GB = 5.75
DECODE_HEADROOM_MARGIN_GB = 0.75


class QwenImage21TurboAdapter(BaseModelAdapter):
    key = "qwen-image-2.1-turbo"
    name = "Qwen-Image 2.1 Turbo"
    modality = "image"
    tasks = ["text-to-image", "image-edit"]
    license = "Qwen Research"
    license_url = "https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE"
    approx_size_gb = 32.5
    memory_profile = MemoryProfile(
        gpu_vram_gb=22.2,
        model_offload_vram_gb=16.5,
        model_offload_ram_gb=34.0,
        seq_offload_vram_gb=8.5,
        seq_offload_ram_gb=18.0,
    )
    description = (
        "High-detail 8-step turbo model with strong text rendering and image editing "
        "(auto text-encoder precision + adaptive decode-time VAE tiling)."
    )
    size_presets = [
        {"id": "square", "label": "Square (1024×1024)", "width": 1024, "height": 1024},
        {"id": "portrait", "label": "Portrait (768×1024)", "width": 768, "height": 1024},
        {"id": "landscape", "label": "Landscape (1024×768)", "width": 1024, "height": 768},
        {"id": "wide", "label": "Wide (1280×768)", "width": 1280, "height": 768},
    ]
    download_specs = [
        RepoDownloadSpec(
            repo_id=QWEN_IMAGE_REPO,
            revision="main",
            allow_patterns=[
                "model_index.json",
                "processor/*",
                "scheduler/*",
                "text_encoder/*",
                "transformer/*",
                "vae/*",
            ],
            ignore_patterns=["assets/*"],
            required_files=(
                "model_index.json",
                "text_encoder/model.safetensors",
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
            ),
        )
    ]

    def __init__(self) -> None:
        super().__init__()
        self.text_encoder_precision: str = "nf4"

    def get_param_schema(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="prompt",
                label="Prompt",
                type="textarea",
                default="",
                placeholder='A vintage travel poster for "KYOTO" with red torii gates, autumn maple leaves, bold retro typography',
                rows=3,
            ),
            ParamSpec(name="width", label="Width", type="int", default=1024, min=512, max=1536, step=32, advanced=True),
            ParamSpec(name="height", label="Height", type="int", default=1024, min=512, max=1536, step=32, advanced=True),
            ParamSpec(
                name="steps",
                label="Steps",
                type="int",
                default=8,
                min=4,
                max=20,
                step=1,
                advanced=True,
                help="Turbo model uses tuned 8-step sample_sigmas by default.",
            ),
            ParamSpec(
                name="true_cfg_scale",
                label="CFG Scale",
                type="number",
                default=1.0,
                min=1.0,
                max=6.0,
                step=0.5,
                advanced=True,
                help="1.0 disables CFG (recommended for Turbo). Set > 1.0 with a negative prompt to enable CFG.",
            ),
            ParamSpec(
                name="negative_prompt",
                label="Negative Prompt",
                type="text",
                default="",
                placeholder="Optional (only used when CFG Scale > 1.0)",
                advanced=True,
            ),
            ParamSpec(name="seed", label="Seed", type="seed", default=-1, advanced=False),
        ]

    def load(
        self,
        *,
        device: str = "cuda:0",
        strategy: str = STRATEGY_GPU,
        options: dict[str, Any] | None = None,
    ) -> None:
        import torch
        from accelerate import cpu_offload
        from diffusers import QwenImage21Pipeline
        from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        snapshot_dir = resolve_local_snapshot(self.download_specs[0])
        te_precision = str((options or {}).get("text_encoder_precision") or "nf4").lower()
        self.text_encoder_precision = te_precision

        if strategy == STRATEGY_MODEL_OFFLOAD:
            # Full model CPU offload requires non-bitsandbytes weights so components shuttle CPU<->GPU
            pipe = QwenImage21Pipeline.from_pretrained(
                snapshot_dir,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            pipe.enable_model_cpu_offload(device=device)
            self.text_encoder_precision = "bf16"
        elif strategy == STRATEGY_SEQ_OFFLOAD:
            if te_precision == "bf16":
                pipe = QwenImage21Pipeline.from_pretrained(
                    snapshot_dir,
                    torch_dtype=torch.bfloat16,
                    local_files_only=True,
                )
                pipe.enable_sequential_cpu_offload(device=device)
            else:
                # Keep NF4 text encoder on GPU (~6 GB VRAM, ~1 GB RAM) and sequentially offload
                # transformer + VAE (~2.5 GB VRAM, ~15 GB RAM) so 12/16 GB GPUs run without 33 GB RAM!
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                    snapshot_dir,
                    subfolder="text_encoder",
                    quantization_config=bnb_config,
                    dtype=torch.bfloat16,
                    device_map={"": device},
                    local_files_only=True,
                )
                pipe = QwenImage21Pipeline.from_pretrained(
                    snapshot_dir,
                    text_encoder=text_encoder,
                    torch_dtype=torch.bfloat16,
                    local_files_only=True,
                )
                cpu_offload(pipe.transformer, execution_device=device)
                cpu_offload(pipe.vae, execution_device=device)
                self.text_encoder_precision = "nf4"
        elif strategy == STRATEGY_GPU:
            if te_precision == "bf16":
                pipe = QwenImage21Pipeline.from_pretrained(
                    snapshot_dir,
                    torch_dtype=torch.bfloat16,
                    local_files_only=True,
                )
                pipe.to(device)
            elif te_precision == "int8":
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)
                text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                    snapshot_dir,
                    subfolder="text_encoder",
                    quantization_config=bnb_config,
                    dtype=torch.bfloat16,
                    device_map={"": device},
                    local_files_only=True,
                )
                pipe = QwenImage21Pipeline.from_pretrained(
                    snapshot_dir,
                    text_encoder=text_encoder,
                    torch_dtype=torch.bfloat16,
                    local_files_only=True,
                )
                pipe.transformer.to(device)
                pipe.vae.to(device)
            else:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                    snapshot_dir,
                    subfolder="text_encoder",
                    quantization_config=bnb_config,
                    dtype=torch.bfloat16,
                    device_map={"": device},
                    local_files_only=True,
                )
                pipe = QwenImage21Pipeline.from_pretrained(
                    snapshot_dir,
                    text_encoder=text_encoder,
                    torch_dtype=torch.bfloat16,
                    local_files_only=True,
                )
                pipe.transformer.to(device)
                pipe.vae.to(device)
        else:
            raise ValueError(f"Unsupported strategy for Qwen-Image 2.1 Turbo: {strategy!r}")

        if hasattr(pipe.vae, "disable_tiling"):
            pipe.vae.disable_tiling()
        if hasattr(pipe.vae, "disable_slicing"):
            pipe.vae.disable_slicing()

        self.loaded_device = device
        self.loaded_strategy = strategy
        self.pipe = pipe

    def run(
        self,
        params: dict[str, Any],
        output_path: Path,
        image: Image.Image | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[OutputFile, dict[str, Any]]:
        if self.pipe is None:
            raise RuntimeError("Qwen-Image 2.1 Turbo pipeline is not loaded")

        import torch

        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Prompt is required")

        steps = int(params.get("steps", 8))
        true_cfg_scale = float(params.get("true_cfg_scale", 1.0))
        negative_prompt = str(params.get("negative_prompt") or "").strip() or None
        seed = resolve_seed(params.get("seed"))

        input_img: Image.Image | None = None
        if image is not None:
            input_img = image.convert("RGBA") if image.mode == "RGBA" else image.convert("RGB")

        width = params.get("width")
        height = params.get("height")
        if width not in (None, ""):
            width = max(512, (int(width) // 32) * 32)
        else:
            width = 1024 if input_img is None else None
        if height not in (None, ""):
            height = max(512, (int(height) // 32) * 32)
        else:
            height = 1024 if input_img is None else None

        generator = torch.Generator(device=self.loaded_device).manual_seed(seed)

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")

        default_sigmas = getattr(self.pipe.config, "sample_sigmas", None)
        if default_sigmas and steps == len(default_sigmas):
            sigmas = None
            effective_steps = len(default_sigmas)
        else:
            sigmas = np.linspace(1.0, 1.0 / steps, steps).tolist()
            effective_steps = steps

        if progress_cb:
            progress_cb(0, effective_steps, "Encoding prompt...")

        cb = make_step_callback(effective_steps, progress_cb, cancel_event, stage="Denoising")

        eff_w = width or (input_img.width if input_img is not None else 1024)
        eff_h = height or (input_img.height if input_img is not None else 1024)
        pixels = eff_w * eff_h
        estimated_decode_gb = NON_TILED_DECODE_COST_1024_GB * (pixels / float(1024 * 1024))
        required_headroom_gb = estimated_decode_gb + DECODE_HEADROOM_MARGIN_GB

        decode_state: dict[str, Any] = {"used_tiling": False}
        orig_decode = self.pipe.vae.decode
        dev_obj = torch.device(self.loaded_device)

        def adaptive_decode(*d_args, **d_kwargs):
            ballast = None
            try:
                ballast_raw = os.environ.get("LLS_TEST_DECODE_BALLAST_GB", "").strip()
                if ballast_raw:
                    ballast_gb = float(ballast_raw)
                    if ballast_gb > 0:
                        ballast = torch.empty(
                            int(ballast_gb * (1024**3)), dtype=torch.uint8, device=dev_obj
                        )
                        logger.info("Allocated test decode ballast of %.2f GiB", ballast_gb)

                free_bytes, _ = torch.cuda.mem_get_info(dev_obj)
                # Also honour LLS_VRAM_LIMIT_GB if active so simulated smaller GPUs trigger adaptive tiling
                limit_raw = os.environ.get("LLS_VRAM_LIMIT_GB", "").strip()
                if limit_raw:
                    limit_bytes = int(float(limit_raw) * (1024**3))
                    alloc_bytes = torch.cuda.memory_allocated(dev_obj)
                    sim_free = max(0, limit_bytes - alloc_bytes)
                    headroom_bytes = min(
                        free_bytes + max(0, torch.cuda.memory_reserved(dev_obj) - alloc_bytes),
                        sim_free,
                    )
                else:
                    reserved_free_bytes = max(
                        0, torch.cuda.memory_reserved(dev_obj) - torch.cuda.memory_allocated(dev_obj)
                    )
                    headroom_bytes = free_bytes + reserved_free_bytes

                headroom_gb = headroom_bytes / float(1024**3)
                logger.info(
                    "Qwen-Image VAE decode headroom: %.2f GiB available, %.2f GiB needed for non-tiled %dx%d",
                    headroom_gb,
                    required_headroom_gb,
                    eff_w,
                    eff_h,
                )

                if headroom_gb >= required_headroom_gb:
                    if hasattr(self.pipe.vae, "disable_tiling"):
                        self.pipe.vae.disable_tiling()
                    try:
                        decode_state["used_tiling"] = False
                        return orig_decode(*d_args, **d_kwargs)
                    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                        if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                            raise
                        logger.warning(
                            "Non-tiled VAE decode hit CUDA OOM (%s); clearing cache and retrying with tiling",
                            exc,
                        )
                        torch.cuda.empty_cache()
                        if hasattr(self.pipe.vae, "enable_tiling"):
                            self.pipe.vae.enable_tiling()
                        decode_state["used_tiling"] = True
                        return orig_decode(*d_args, **d_kwargs)
                else:
                    if hasattr(self.pipe.vae, "enable_tiling"):
                        self.pipe.vae.enable_tiling()
                    decode_state["used_tiling"] = True
                    return orig_decode(*d_args, **d_kwargs)
            finally:
                if hasattr(self.pipe.vae, "disable_tiling"):
                    self.pipe.vae.disable_tiling()
                if ballast is not None:
                    del ballast
                    torch.cuda.empty_cache()

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "true_cfg_scale": true_cfg_scale,
            "num_inference_steps": effective_steps,
            "generator": generator,
            "use_kv_cache": False,
            "callback_on_step_end": cb,
            "callback_on_step_end_tensor_inputs": ["latents"],
        }
        if sigmas is not None:
            call_kwargs["sigmas"] = sigmas
        if negative_prompt and true_cfg_scale > 1.0:
            call_kwargs["negative_prompt"] = negative_prompt
        if input_img is not None:
            call_kwargs["image"] = input_img
        if width is not None:
            call_kwargs["width"] = width
        if height is not None:
            call_kwargs["height"] = height

        self.pipe.vae.decode = adaptive_decode
        try:
            result = self.pipe(**call_kwargs)
        finally:
            self.pipe.vae.decode = orig_decode
            if hasattr(self.pipe, "maybe_free_model_hooks"):
                self.pipe.maybe_free_model_hooks()

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")

        out_image: Image.Image = result.images[0]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_image.save(output_path, format="PNG")

        resolved = {
            "prompt": prompt,
            "width": out_image.width,
            "height": out_image.height,
            "steps": effective_steps,
            "true_cfg_scale": true_cfg_scale,
            "negative_prompt": negative_prompt or "",
            "seed": seed,
        }
        return (
            OutputFile(
                path=output_path,
                media_type="image/png",
                width=out_image.width,
                height=out_image.height,
                sidecar_extra={
                    "vae_tiling": bool(decode_state["used_tiling"]),
                    "text_encoder_precision": self.text_encoder_precision,
                },
            ),
            resolved,
        )
