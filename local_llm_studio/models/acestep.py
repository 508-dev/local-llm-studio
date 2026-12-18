from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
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


class AceStepAdapter(BaseModelAdapter):
    key = "ace-step-1.5-xl-turbo"
    name = "ACE-Step 1.5 XL Turbo"
    modality = "music"
    tasks = ["text-to-music"]
    license = "MIT"
    license_url = "https://huggingface.co/ACE-Music/acestep-v15-xl-turbo-diffusers"
    approx_size_gb = 11.1
    memory_profile = MemoryProfile(
        gpu_vram_gb=14.4,
        model_offload_vram_gb=9.5,
        model_offload_ram_gb=13.0,
        seq_offload_vram_gb=3.5,
        seq_offload_ram_gb=13.0,
    )
    description = "Fast 8-step text-to-music generator with lyrics, tempo, and key control (48 kHz stereo WAV)."
    size_presets = []
    download_specs = [
        RepoDownloadSpec(
            repo_id="ACE-Music/acestep-v15-xl-turbo-diffusers",
            revision="main",
            allow_patterns=[
                "model_index.json",
                "condition_encoder/*",
                "scheduler/*",
                "silence_latent.pt",
                "text_encoder/*",
                "tokenizer/*",
                "transformer/*",
                "vae/*",
            ],
            required_files=(
                "model_index.json",
                "condition_encoder/diffusion_pytorch_model.safetensors",
                "text_encoder/model.safetensors",
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
            ),
        )
    ]

    def get_param_schema(self) -> list[ParamSpec]:
        return [
            ParamSpec(
                name="prompt",
                label="Style / Prompt",
                type="textarea",
                default="",
                placeholder="Warm indie folk acoustic guitar, soft brushed drums, mellow vocals, intimate studio mix",
                rows=3,
            ),
            ParamSpec(
                name="lyrics",
                label="Lyrics",
                type="textarea",
                default="",
                placeholder="[verse]\nMorning coffee by the windowpane\nSoft light dancing in the autumn rain\n[chorus]\nTake it slow and let the melody stay",
                rows=5,
                help="Use [verse], [chorus], [bridge], or [Instrumental] tags.",
            ),
            ParamSpec(
                name="audio_duration",
                label="Duration (seconds)",
                type="number",
                default=30,
                min=5,
                max=180,
                step=5,
                advanced=False,
            ),
            ParamSpec(
                name="bpm",
                label="BPM",
                type="int",
                default=120,
                min=40,
                max=220,
                step=1,
                advanced=True,
                help="Leave blank or 0 to let the model decide.",
            ),
            ParamSpec(
                name="keyscale",
                label="Key / Scale",
                type="select",
                default="C major",
                choices=[
                    {"value": "", "label": "Auto"},
                    "C major",
                    "A minor",
                    "G major",
                    "E minor",
                    "D major",
                    "B minor",
                    "F major",
                    "D minor",
                    "A major",
                    "F# minor",
                    "Bb major",
                    "G minor",
                    "Eb major",
                    "C minor",
                ],
                advanced=True,
            ),
            ParamSpec(
                name="timesignature",
                label="Time Signature",
                type="select",
                default="4",
                choices=[
                    {"value": "", "label": "Auto"},
                    {"value": "4", "label": "4/4"},
                    {"value": "3", "label": "3/4"},
                    {"value": "6", "label": "6/8"},
                    {"value": "2", "label": "2/4"},
                ],
                advanced=True,
            ),
            ParamSpec(
                name="vocal_language",
                label="Vocal Language",
                type="select",
                default="en",
                choices=[
                    {"value": "en", "label": "English"},
                    {"value": "zh", "label": "Chinese"},
                    {"value": "ja", "label": "Japanese"},
                    {"value": "ko", "label": "Korean"},
                    {"value": "es", "label": "Spanish"},
                    {"value": "fr", "label": "French"},
                    {"value": "de", "label": "German"},
                ],
                advanced=True,
            ),
            ParamSpec(
                name="steps",
                label="Steps",
                type="int",
                default=8,
                min=4,
                max=24,
                step=1,
                advanced=True,
                help="Turbo checkpoint is tuned for 8 steps.",
            ),
            ParamSpec(name="shift", label="Schedule Shift", type="number", default=3.0, min=1.0, max=5.0, step=0.5, advanced=True),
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
        from diffusers import AceStepPipeline

        snapshot_dir = resolve_local_snapshot(self.download_specs[0])
        pipe = AceStepPipeline.from_pretrained(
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
            raise RuntimeError("ACE-Step pipeline is not loaded")

        import torch

        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Style / prompt is required")

        lyrics = str(params.get("lyrics") or "")
        audio_duration = max(5.0, min(180.0, float(params.get("audio_duration", 30.0))))
        steps = int(params.get("steps", 8))
        shift = float(params.get("shift", 3.0))
        vocal_language = str(params.get("vocal_language") or "en")
        keyscale = str(params.get("keyscale") or "").strip() or None
        timesignature = str(params.get("timesignature") or "").strip() or None
        raw_bpm = params.get("bpm")
        bpm: int | None = int(raw_bpm) if raw_bpm not in (None, "", 0, "0") else None
        seed = resolve_seed(params.get("seed"))

        generator = torch.Generator(device=self.loaded_device).manual_seed(seed)

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")

        if progress_cb:
            progress_cb(0, steps, "Encoding prompt & lyrics...")

        cb = make_step_callback(steps, progress_cb, cancel_event, stage="Denoising")

        try:
            result = self.pipe(
                prompt=prompt,
                lyrics=lyrics,
                audio_duration=audio_duration,
                vocal_language=vocal_language,
                num_inference_steps=steps,
                guidance_scale=1.0,
                shift=shift,
                bpm=bpm,
                keyscale=keyscale,
                timesignature=timesignature,
                generator=generator,
                callback_on_step_end=cb,
                callback_on_step_end_tensor_inputs=["latents"],
            )
        finally:
            if hasattr(self.pipe, "maybe_free_model_hooks"):
                self.pipe.maybe_free_model_hooks()

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")

        audio = result.audios[0].detach().cpu().float().numpy()
        if audio.ndim == 2:
            audio = audio.T
        audio = np.clip(audio, -1.0, 1.0)
        sample_rate = int(getattr(self.pipe, "sample_rate", 48000))
        actual_duration = float(audio.shape[0]) / float(sample_rate)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), audio, sample_rate, subtype="PCM_16")

        resolved = {
            "prompt": prompt,
            "lyrics": lyrics,
            "audio_duration": audio_duration,
            "bpm": bpm if bpm is not None else "",
            "keyscale": keyscale or "",
            "timesignature": timesignature or "",
            "vocal_language": vocal_language,
            "steps": steps,
            "shift": shift,
            "seed": seed,
        }
        return (
            OutputFile(
                path=output_path,
                media_type="audio/wav",
                duration_s=actual_duration,
                sample_rate=sample_rate,
            ),
            resolved,
        )
