from __future__ import annotations

import logging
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
    make_step_callback,
    resolve_local_snapshot,
    resolve_seed,
)

logger = logging.getLogger(__name__)

WAN_REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
UMT5_GGUF_REPO = "city96/umt5-xxl-encoder-gguf"
UMT5_GGUF_FILE = "umt5-xxl-encoder-Q8_0.gguf"
CAUSVID_REPO = "Kijai/WanVideo_comfy"
CAUSVID_REV = "8260d429d19fd7a72304cad059160b95d843913f"
CAUSVID_FILE = "Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors"

DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, walking backwards"
)


class Wan21Adapter(BaseModelAdapter):
    key = "wan-2.1-1.3b"
    name = "Wan 2.1 T2V 1.3B"
    modality = "video"
    tasks = ["text-to-video"]
    license = "Apache 2.0 (CausVid LoRA NC)"
    license_url = "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    approx_size_gb = 12.3
    memory_profile = MemoryProfile(
        gpu_vram_gb=25.5,
        model_offload_vram_gb=14.0,
        model_offload_ram_gb=25.0,
        seq_offload_vram_gb=10.5,
        seq_offload_ram_gb=24.0,
    )
    description = "Text-to-video (832×480, 16 fps) with Q8_0 GGUF UMT5 encoder and optional CausVid fast LoRA."
    size_presets = [
        {"id": "landscape", "label": "Landscape (832×480)", "width": 832, "height": 480},
        {"id": "portrait", "label": "Portrait (480×832)", "width": 480, "height": 832},
        {"id": "square", "label": "Square (640×640)", "width": 640, "height": 640},
    ]
    download_specs = [
        RepoDownloadSpec(
            repo_id=WAN_REPO,
            revision="main",
            allow_patterns=[
                "model_index.json",
                "scheduler/*",
                "text_encoder/config.json",
                "tokenizer/*",
                "transformer/*",
                "vae/*",
            ],
            required_files=(
                "model_index.json",
                "text_encoder/config.json",
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
            ),
        ),
        RepoDownloadSpec(
            repo_id=UMT5_GGUF_REPO,
            revision="main",
            allow_patterns=[UMT5_GGUF_FILE],
            required_files=(UMT5_GGUF_FILE,),
        ),
        RepoDownloadSpec(
            repo_id=CAUSVID_REPO,
            revision=CAUSVID_REV,
            allow_patterns=[CAUSVID_FILE],
            required_files=(CAUSVID_FILE,),
        ),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._causvid_loaded = False
        self._causvid_enabled = False
        self._causvid_dir: str | None = None

    def get_param_schema(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="prompt",
                label="Prompt",
                type="textarea",
                default="",
                placeholder="A golden retriever running joyfully along a sunny beach, ocean waves splashing, cinematic 35mm film",
                rows=3,
            ),
            ParamSpec(
                name="num_frames",
                label="Length",
                type="select",
                default=33,
                choices=[
                    {"value": 33, "label": "33 frames (~2.1s @ 16fps)"},
                    {"value": 81, "label": "81 frames (~5.1s @ 16fps)"},
                ],
                advanced=False,
            ),
            ParamSpec(
                name="fast_causvid",
                label="Fast (CausVid LoRA — 8 steps, non-commercial)",
                type="boolean",
                default=False,
                advanced=False,
                help="Uses the non-commercial CausVid LoRA for fast 8-step video generation (CFG=1.0).",
            ),
            ParamSpec(name="width", label="Width", type="int", default=832, min=256, max=1280, step=16, advanced=True),
            ParamSpec(name="height", label="Height", type="int", default=480, min=256, max=1280, step=16, advanced=True),
            ParamSpec(
                name="steps",
                label="Steps",
                type="int",
                default=30,
                min=4,
                max=50,
                step=1,
                advanced=True,
                help="Base Wan uses 30–50 steps; Fast (CausVid) overrides to 8 steps if left at default.",
            ),
            ParamSpec(
                name="guidance_scale",
                label="Guidance Scale",
                type="number",
                default=5.0,
                min=1.0,
                max=12.0,
                step=0.5,
                advanced=True,
            ),
            ParamSpec(
                name="negative_prompt",
                label="Negative Prompt",
                type="textarea",
                default=DEFAULT_NEGATIVE_PROMPT,
                rows=2,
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
        from diffusers import AutoencoderKLWan, WanPipeline
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
        from transformers import UMT5Config, UMT5EncoderModel

        base_dir = resolve_local_snapshot(self.download_specs[0])
        gguf_dir = resolve_local_snapshot(self.download_specs[1])
        self._causvid_dir = resolve_local_snapshot(self.download_specs[2])

        text_cfg = UMT5Config.from_pretrained(Path(base_dir) / "text_encoder", local_files_only=True)
        text_encoder = UMT5EncoderModel.from_pretrained(
            gguf_dir,
            gguf_file=UMT5_GGUF_FILE,
            config=text_cfg,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        vae = AutoencoderKLWan.from_pretrained(
            base_dir,
            subfolder="vae",
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        pipe = WanPipeline.from_pretrained(
            base_dir,
            text_encoder=text_encoder,
            vae=vae,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
        apply_pipeline_strategy(pipe, device, strategy)
        self.loaded_device = device
        self.loaded_strategy = strategy
        self.pipe = pipe
        self._causvid_loaded = False
        self._causvid_enabled = False

    def unload(self) -> None:
        self._causvid_loaded = False
        self._causvid_enabled = False
        self._causvid_dir = None
        super().unload()

    def _set_causvid(self, enable: bool) -> None:
        if self.pipe is None:
            return
        if enable and not self._causvid_loaded:
            if not self._causvid_dir:
                raise RuntimeError("CausVid LoRA directory not resolved")
            logger.info("Loading CausVid LoRA from %s", self._causvid_dir)
            self.pipe.load_lora_weights(
                self._causvid_dir,
                weight_name=CAUSVID_FILE,
                adapter_name="causvid",
            )
            self._causvid_loaded = True
            self._causvid_enabled = True
        elif enable and not self._causvid_enabled:
            self.pipe.enable_lora()
            self._causvid_enabled = True
        elif not enable and self._causvid_enabled:
            self.pipe.disable_lora()
            self._causvid_enabled = False

    def run(
        self,
        params: dict[str, Any],
        output_path: Path,
        image: Image.Image | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[OutputFile, dict[str, Any]]:
        import torch
        from diffusers.utils import export_to_video

        if self.pipe is None:
            raise RuntimeError("Wan 2.1 pipeline is not loaded")

        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Prompt is required")

        width = max(256, (int(params.get("width", 832)) // 16) * 16)
        height = max(256, (int(params.get("height", 480)) // 16) * 16)
        num_frames = int(params.get("num_frames", 33))
        if num_frames not in (33, 81):
            num_frames = max(9, ((num_frames - 1) // 4) * 4 + 1)

        fast_causvid = bool(params.get("fast_causvid", False))
        steps = int(params.get("steps", 30))
        guidance_scale = float(params.get("guidance_scale", 5.0))
        negative_prompt = str(params.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT)

        if fast_causvid:
            self._set_causvid(True)
            if steps > 12:
                steps = 8
            if guidance_scale > 1.5:
                guidance_scale = 1.0
        else:
            self._set_causvid(False)

        seed = resolve_seed(params.get("seed"))
        generator = torch.Generator(device=self.loaded_device).manual_seed(seed)

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")

        if progress_cb:
            progress_cb(0, steps, "Encoding prompt...")

        cb = make_step_callback(steps, progress_cb, cancel_event, stage="Denoising video")

        try:
            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt if guidance_scale > 1.0 else None,
                width=width,
                height=height,
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                callback_on_step_end=cb,
                callback_on_step_end_tensor_inputs=["latents"],
            )
        finally:
            if hasattr(self.pipe, "maybe_free_model_hooks"):
                self.pipe.maybe_free_model_hooks()

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")

        if progress_cb:
            progress_cb(steps, steps, "Encoding MP4...")

        frames = result.frames[0]
        fps = 16
        output_path.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output_path), fps=fps)

        duration_s = len(frames) / float(fps)
        resolved = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fast_causvid": fast_causvid,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
        }
        return (
            OutputFile(
                path=output_path,
                media_type="video/mp4",
                width=width,
                height=height,
                duration_s=duration_s,
                fps=fps,
            ),
            resolved,
        )
