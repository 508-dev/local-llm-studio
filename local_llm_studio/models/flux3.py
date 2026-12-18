from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from PIL import Image

from ..planner import STRATEGY_GPU, STRATEGY_MODEL_OFFLOAD, STRATEGY_SEQ_OFFLOAD, MemoryProfile
from .base import (
    BaseModelAdapter,
    JobCancelledError,
    OutputFile,
    ParamSpec,
    ProgressCallback,
    RepoDownloadSpec,
    resolve_local_snapshot,
    resolve_seed,
    wrap_scheduler_step,
)

FLUX3_REPO = "unsloth/flux-3-image-klein"


class Flux3KleinAdapter(BaseModelAdapter):
    key = "flux-3-klein"
    name = "FLUX.3 Klein"
    modality = "image"
    tasks = ["text-to-image", "image-edit"]
    license = "FLUX Kommunity"
    license_url = "https://huggingface.co/unsloth/flux-3-image-klein/blob/main/LICENSE.md"
    approx_size_gb = 20.3
    memory_profile = MemoryProfile(
        gpu_vram_gb=24.0,
        model_offload_vram_gb=13.0,
        model_offload_ram_gb=21.5,
        seq_offload_vram_gb=3.5,
        seq_offload_ram_gb=18.5,
    )
    description = "Step-distilled FLUX.3 Klein modular pipeline (16 steps, no CFG) supporting text-to-image and reference editing."
    size_presets = [
        {"id": "square", "label": "Square (1024×1024)", "width": 1024, "height": 1024},
        {"id": "portrait", "label": "Portrait (768×1024)", "width": 768, "height": 1024},
        {"id": "landscape", "label": "Landscape (1024×768)", "width": 1024, "height": 768},
        {"id": "wide", "label": "Wide (1280×768)", "width": 1280, "height": 768},
    ]
    download_specs = [
        RepoDownloadSpec(
            repo_id=FLUX3_REPO,
            revision="main",
            allow_patterns=[
                "modular_model_index.json",
                "config.json",
                "manifest.json",
                "text_encoder/*",
                "tokenizer*/*",
                "transformer/*",
                "vae/*",
                "scheduler/*",
            ],
            ignore_patterns=[
                "model.safetensors",
                "ae.safetensors",
                "variants/*",
                "assets/*",
                "*.jpg",
                "*.png",
            ],
            required_files=(
                "modular_model_index.json",
                "text_encoder/model-00001-of-00002.safetensors",
                "text_encoder/model-00002-of-00002.safetensors",
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
            ),
        )
    ]

    def __init__(self) -> None:
        super().__init__()
        self._offload_hooks: list[Any] = []

    def get_param_schema(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="prompt",
                label="Prompt",
                type="textarea",
                default="",
                placeholder="A sunlit ceramic coffee cup on a rustic oak table, morning steam rising, editorial photography",
                rows=3,
            ),
            ParamSpec(name="width", label="Width", type="int", default=1024, min=256, max=1536, step=16, advanced=True),
            ParamSpec(name="height", label="Height", type="int", default=1024, min=256, max=1536, step=16, advanced=True),
            ParamSpec(
                name="steps",
                label="Steps",
                type="int",
                default=16,
                min=4,
                max=32,
                step=1,
                advanced=True,
                help="Step-distilled FLUX.3 Klein uses 16 steps (no CFG).",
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
        from accelerate import cpu_offload, cpu_offload_with_hook
        from diffusers.models import AutoencoderKLFlux2, Flux3Transformer2DModel
        from diffusers.modular_pipelines.flux3 import Flux3DistilledAutoBlocks
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        snapshot_dir = resolve_local_snapshot(self.download_specs[0])

        # Pop prompt_upsampler so we encode the prompt directly without the gated -pup repo
        blocks = Flux3DistilledAutoBlocks()
        blocks.sub_blocks.pop("prompt_upsampler", None)
        pipe = blocks.init_pipeline()

        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot_dir,
            subfolder="text_encoder",
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        tokenizer = AutoProcessor.from_pretrained(
            snapshot_dir,
            subfolder="text_encoder",
            local_files_only=True,
        )
        transformer = Flux3Transformer2DModel.from_pretrained(
            snapshot_dir,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        vae = AutoencoderKLFlux2.from_pretrained(
            snapshot_dir,
            subfolder="vae",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

        pipe.update_components(
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=transformer,
            vae=vae,
        )

        self._offload_hooks = []
        if strategy == STRATEGY_GPU:
            pipe.to(device)
        elif strategy == STRATEGY_MODEL_OFFLOAD:
            prev_hook = None
            for comp in (pipe.text_encoder, pipe.transformer, pipe.vae):
                _, prev_hook = cpu_offload_with_hook(comp, execution_device=device, prev_module_hook=prev_hook)
                self._offload_hooks.append(prev_hook)
            # Close the ring so text_encoder offloads vae on the next job
            if hasattr(pipe.text_encoder, "_hf_hook") and prev_hook is not None:
                pipe.text_encoder._hf_hook.prev_module_hook = prev_hook
            for h in self._offload_hooks:
                h.offload()
        elif strategy == STRATEGY_SEQ_OFFLOAD:
            for comp in (pipe.text_encoder, pipe.transformer, pipe.vae):
                cpu_offload(comp, execution_device=device)
        else:
            raise ValueError(f"Unsupported strategy for FLUX.3 Klein: {strategy!r}")

        self.loaded_device = device
        self.loaded_strategy = strategy
        self.pipe = pipe

    def unload(self) -> None:
        self._offload_hooks = []
        super().unload()

    def run(
        self,
        params: dict[str, Any],
        output_path: Path,
        image: Image.Image | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[OutputFile, dict[str, Any]]:
        if self.pipe is None:
            raise RuntimeError("FLUX.3 Klein pipeline is not loaded")

        import torch

        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Prompt is required")

        steps = int(params.get("steps", 16))
        seed = resolve_seed(params.get("seed"))

        input_img = image.convert("RGB") if image is not None else None

        width = params.get("width")
        height = params.get("height")
        if input_img is None:
            width = max(256, (int(width or 1024) // 16) * 16)
            height = max(256, (int(height or 1024) // 16) * 16)
        else:
            width = max(256, (int(width) // 16) * 16) if width not in (None, "") else None
            height = max(256, (int(height) // 16) * 16) if height not in (None, "") else None

        generator = torch.Generator(device=self.loaded_device).manual_seed(seed)

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")

        if progress_cb:
            progress_cb(0, steps, "Encoding prompt...")

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "num_inference_steps": steps,
            "generator": generator,
            "output": "images",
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
                images = self.pipe(**call_kwargs)
        finally:
            for h in self._offload_hooks:
                try:
                    h.offload()
                except Exception:
                    pass

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")

        out_image: Image.Image = images[0]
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
