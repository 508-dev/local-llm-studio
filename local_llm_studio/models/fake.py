from __future__ import annotations

import threading
import time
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
    resolve_seed,
)


class FakeTestAdapter(BaseModelAdapter):
    """CPU-only solid-color PNG adapter enabled only when LLS_ENABLE_FAKE_MODEL=1 (for CI)."""

    key = "fake-test"
    name = "Fake Test Model (CI)"
    modality = "image"
    tasks = ["text-to-image", "image-edit"]
    license = "MIT"
    approx_size_gb = 0.0
    uses_cuda = False
    memory_profile = MemoryProfile(
        gpu_vram_gb=0.0,
        model_offload_vram_gb=0.0,
        model_offload_ram_gb=0.0,
        seq_offload_vram_gb=0.0,
        seq_offload_ram_gb=0.0,
    )
    description = "Synthetic solid-color PNG generator used to test the queue/child-worker pipeline without a GPU."
    size_presets = [
        {"id": "square", "label": "Square (256×256)", "width": 256, "height": 256},
    ]
    download_specs = []

    def get_param_schema(self) -> list[ParamSpec]:
        return [
            ParamSpec(name="prompt", label="Prompt", type="textarea", default="", rows=2),
            ParamSpec(name="width", label="Width", type="int", default=256, min=64, max=1024, step=64, advanced=True),
            ParamSpec(name="height", label="Height", type="int", default=256, min=64, max=1024, step=64, advanced=True),
            ParamSpec(name="steps", label="Steps", type="int", default=3, min=1, max=20, step=1, advanced=True),
            ParamSpec(name="step_delay_s", label="Step delay (s)", type="number", default=0.02, min=0.0, max=2.0, step=0.02, advanced=True),
            ParamSpec(name="seed", label="Seed", type="seed", default=-1),
        ]

    def load(
        self,
        *,
        device: str = "cpu",
        strategy: str = STRATEGY_GPU,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.loaded_device = "cpu"
        self.loaded_strategy = strategy
        self.pipe = {"fake": True}

    def run(
        self,
        params: dict[str, Any],
        output_path: Path,
        image: Image.Image | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[OutputFile, dict[str, Any]]:
        if self.pipe is None:
            raise RuntimeError("Fake adapter is not loaded")

        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Prompt is required")

        width = max(64, min(1024, int(params.get("width") or 256)))
        height = max(64, min(1024, int(params.get("height") or 256)))
        steps = max(1, min(20, int(params.get("steps") or 3)))
        step_delay = max(0.0, min(2.0, float(params.get("step_delay_s", 0.02))))
        seed = resolve_seed(params.get("seed"))

        if progress_cb:
            progress_cb(0, steps, "Preparing...")

        for step in range(1, steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Cancelled")
            if step_delay > 0:
                time.sleep(step_delay)
            if progress_cb:
                progress_cb(step, steps, "Denoising")

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Cancelled")

        r = (seed * 37) % 256
        g = (seed * 73) % 256
        b = (seed * 131) % 256
        if image is not None:
            r = (r + 80) % 256
        img = Image.new("RGB", (width, height), (r, g, b))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path, format="PNG")

        resolved = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "seed": seed,
        }
        return (
            OutputFile(
                path=output_path,
                media_type="image/png",
                width=width,
                height=height,
            ),
            resolved,
        )
