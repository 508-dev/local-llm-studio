# Adding a Model

Every model in Local LLM Studio is a self-contained subclass of `BaseModelAdapter` under `local_llm_studio/models/`. Adding a new model requires **no frontend changes**: the UI dynamically renders its tabs, parameter form, size presets, license info, and memory strategy badges from the adapter's metadata.

## 1. Create an Adapter

Create a new file in `local_llm_studio/models/<your_model>.py`:

```python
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
    make_step_callback,
    resolve_local_snapshot,
    resolve_seed,
)


class MyModelAdapter(BaseModelAdapter):
    key = "my-model"                       # URL-safe slug; env override is LLS_OFFLOAD_MY_MODEL
    name = "My Model"                      # Display name
    modality = "image"                     # "image" | "video" | "music"
    tasks = ["text-to-image"]              # Add "image-edit" if input image is supported
    license = "Apache 2.0"
    license_url = "https://huggingface.co/org/my-model"
    approx_size_gb = 6.5                   # Approximate download size shown before download
    memory_profile = MemoryProfile(
        gpu_vram_gb=10.0,                  # Peak VRAM + ~1 GB safety margin on GPU
        model_offload_vram_gb=7.0,         # Peak VRAM under enable_model_cpu_offload
        model_offload_ram_gb=9.0,          # Peak host RAM under model offload
        seq_offload_vram_gb=3.5,           # Peak VRAM under enable_sequential_cpu_offload
        seq_offload_ram_gb=9.0,            # Peak host RAM under sequential offload
    )
    description = "Short one-line description."
    size_presets = [
        {"id": "square", "label": "Square (1024×1024)", "width": 1024, "height": 1024},
    ]
    download_specs = [
        RepoDownloadSpec(
            repo_id="org/my-model",
            revision="main",
            allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"],
            required_files=("model_index.json", "transformer/diffusion_pytorch_model.safetensors"),
        )
    ]

    def get_param_schema(self) -> list[ParamSpec]:
        return [
            ParamSpec(name="prompt", label="Prompt", type="textarea", default="", rows=3),
            ParamSpec(name="width", label="Width", type="int", default=1024, min=256, max=1536, step=16, advanced=True),
            ParamSpec(name="height", label="Height", type="int", default=1024, min=256, max=1536, step=16, advanced=True),
            ParamSpec(name="steps", label="Steps", type="int", default=8, min=1, max=50, step=1, advanced=True),
            ParamSpec(name="seed", label="Seed", type="seed", default=-1, advanced=False),
        ]

    def load(
        self,
        *,
        device: str = "cuda:0",
        strategy: str = STRATEGY_GPU,
        options: dict[str, Any] | None = None,
    ) -> None:
        # Import torch and diffusers lazily inside load()/run() so the parent server stays CUDA-free!
        import torch
        from diffusers import DiffusionPipeline

        snapshot_dir = resolve_local_snapshot(self.download_specs[0])
        pipe = DiffusionPipeline.from_pretrained(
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
        import torch

        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Prompt is required")
        steps = int(params.get("steps", 8))
        seed = resolve_seed(params.get("seed"))
        generator = torch.Generator(device=self.loaded_device).manual_seed(seed)

        cb = make_step_callback(steps, progress_cb, cancel_event)
        try:
            result = self.pipe(
                prompt=prompt,
                num_inference_steps=steps,
                generator=generator,
                callback_on_step_end=cb,
            )
        finally:
            if hasattr(self.pipe, "maybe_free_model_hooks"):
                self.pipe.maybe_free_model_hooks()

        if cancel_event and cancel_event.is_set():
            raise JobCancelledError("Cancelled")

        out_img = result.images[0]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_img.save(output_path, format="PNG")
        return (
            OutputFile(path=output_path, media_type="image/png", width=out_img.width, height=out_img.height),
            {"prompt": prompt, "steps": steps, "seed": seed, "width": out_img.width, "height": out_img.height},
        )
```

## 2. Register the Adapter

Add an instance of your adapter to `build_registry()` in `local_llm_studio/models/registry.py`.

## 3. Rules to Follow

1. **Never import `torch` or `diffusers` at module top level.** Only import them inside `load()` and `run()`. The parent process imports `registry.py` at startup and must never initialize CUDA.
2. **Always use `device` (never literal `"cuda"` or `"cuda:0"`).** Use `self.loaded_device` for `torch.Generator(device=...)` and any manual `.to(...)` calls.
3. **Always support cancellation.** Pass `make_step_callback(...)` to pipelines supporting `callback_on_step_end`, or wrap `pipe.scheduler` with `wrap_scheduler_step(...)` for pipelines that do not.
4. **Always call `maybe_free_model_hooks()` in a `finally:` block** when offload hooks are active so GPU memory is returned between jobs.
5. **Use `resolve_local_snapshot()` with `local_files_only=True`** inside `load()` so generation never makes surprise network calls.
6. **Measure your `MemoryProfile`** at full GPU, `LLS_VRAM_LIMIT_GB=16`, and `LLS_VRAM_LIMIT_GB=12` (including host RAM `peak_ram_gb`) so the strategy planner picks safe strategies on smaller GPUs and lower-RAM hosts.
