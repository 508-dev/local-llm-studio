from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from PIL import Image

from ..planner import STRATEGY_GPU, MemoryProfile
from .base import (
    BaseModelAdapter,
    JobCancelledError,
    OutputFile,
    ParamSpec,
    ProgressCallback,
    RepoDownloadSpec,
    apply_pipeline_strategy,
    resolve_local_snapshot,
    resolve_seed,
    wrap_scheduler_step,
)


class DreamLiteAdapter(BaseModelAdapter):
    key = "dreamlite"
    name = "DreamLite mobile"
    modality = "image"
    tasks = ["text-to-image", "image-edit"]
    license = "CC BY-NC 4.0"
    license_url = "https://creativecommons.org/licenses/by-nc/4.0/"
    approx_size_gb = 5.1
    memory_profile = MemoryProfile(
        gpu_vram_gb=7.0,
        model_offload_vram_gb=5.5,
        model_offload_ram_gb=6.5,
        seq_offload_vram_gb=2.5,
        seq_offload_ram_gb=6.5,
    )
    description = "Fast 4-step distilled text-to-image and instruction-editing model (~5 GB)."
    size_presets = [
        {"id": "square", "label": "Square (1024×1024)", "width": 1024, "height": 1024},
        {"id": "portrait", "label": "Portrait (768×1024)", "width": 768, "height": 1024},
        {"id": "landscape", "label": "Landscape (1024×768)", "width": 1024, "height": 768},
        {"id": "fast-square", "label": "Fast (512×512)", "width": 512, "height": 512},
    ]
    download_specs = [
        RepoDownloadSpec(
            repo_id="carlofkl/DreamLite-mobile",
            revision="diffusers",
            allow_patterns=[
                "model_index.json",
                "processor/*",
                "scheduler/*",
                "text_encoder/*",
                "tokenizer/*",
                "unet/*",
                "vae/*",
            ],
            required_files=(
                "model_index.json",
                "text_encoder/model.safetensors",
                "unet/diffusion_pytorch_model.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
            ),
        )
    ]

    def get_param_schema(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="prompt",
                label="Prompt",
                type="textarea",
                default="",
                placeholder="A serene mountain lake at sunrise, misty pine trees, warm golden light",
                rows=3,
            ),
            ParamSpec(name="width", label="Width", type="int", default=1024, min=256, max=1536, step=16, advanced=True),
            ParamSpec(name="height", label="Height", type="int", default=1024, min=256, max=1536, step=16, advanced=True),
            ParamSpec(
                name="steps",
                label="Steps",
                type="int",
                default=4,
                min=1,
                max=12,
                step=1,
                advanced=True,
                help="Distilled for 4 steps (no CFG).",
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
        from diffusers import DreamLiteMobilePipeline

        snapshot_dir = resolve_local_snapshot(self.download_specs[0])
        pipe = DreamLiteMobilePipeline.from_pretrained(
            snapshot_dir,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        apply_pipeline_strategy(pipe, device, strategy)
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
            raise RuntimeError("DreamLite pipeline is not loaded")

        import torch

        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Prompt is required")

        steps = int(params.get("steps", 4))
        seed = resolve_seed(params.get("seed"))

        input_img = image.convert("RGB") if image is not None else None

        width = params.get("width")
        height = params.get("height")
        if width is not None and width != "":
            width = max(256, (int(width) // 16) * 16)
        else:
            width = 1024 if input_img is None else None
        if height is not None and height != "":
            height = max(256, (int(height) // 16) * 16)
        else:
            height = 1024 if input_img is None else None

        generator = torch.Generator(device=self.loaded_device).manual_seed(seed)

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")

        if progress_cb:
            progress_cb(0, steps, "Encoding prompt...")

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "num_inference_steps": steps,
            "generator": generator,
        }
        if input_img is not None:
            call_kwargs["image"] = input_img
        if width is not None:
            call_kwargs["width"] = width
        if height is not None:
            call_kwargs["height"] = height

        try:
            with wrap_scheduler_step(
                self.pipe.scheduler,
                total_steps=steps,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
                stage="Denoising",
            ):
                result = self.pipe(**call_kwargs)
        finally:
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
            "steps": steps,
            "seed": seed,
        }
        return (
            OutputFile(
                path=output_path,
                media_type="image/png",
                width=out_image.width,
                height=out_image.height,
            ),
            resolved,
        )
