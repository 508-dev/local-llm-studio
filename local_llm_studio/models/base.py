from __future__ import annotations

import contextlib
import gc
import logging
import random
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from huggingface_hub import snapshot_download, try_to_load_from_cache
from PIL import Image

from ..planner import STRATEGY_GPU, STRATEGY_MODEL_OFFLOAD, STRATEGY_SEQ_OFFLOAD, MemoryProfile

logger = logging.getLogger(__name__)


class JobCancelledError(Exception):
    """Raised inside a step hook when the user cancels a running job."""


@dataclass(frozen=True)
class RepoDownloadSpec:
    repo_id: str
    revision: str = "main"
    allow_patterns: list[str] | None = None
    ignore_patterns: list[str] | None = None
    required_files: tuple[str, ...] = ("model_index.json",)


@dataclass
class OutputFile:
    path: Path
    media_type: str
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    fps: int | None = None
    sample_rate: int | None = None
    sidecar_extra: dict[str, Any] | None = None


@dataclass
class ParamSpec:
    name: str
    label: str
    type: str  # textarea | text | int | number | select | boolean | seed
    default: Any = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[dict[str, Any]] | list[Any] | None = None
    advanced: bool = False
    placeholder: str = ""
    help: str = ""
    rows: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


ProgressCallback = Callable[[int, int, str | None], None]


def resolve_local_snapshot(spec: RepoDownloadSpec) -> str:
    """Resolve the local HF cache snapshot directory for a RepoDownloadSpec without network calls."""
    first_file = spec.required_files[0]
    cached = try_to_load_from_cache(
        repo_id=spec.repo_id,
        filename=first_file,
        revision=spec.revision,
    )
    if not isinstance(cached, str) or not Path(cached).is_file():
        raise FileNotFoundError(f"Cached file {first_file!r} not found for {spec.repo_id}")
    snap = Path(cached)
    for _ in range(len(Path(first_file).parts)):
        snap = snap.parent
    return str(snap)


def resolve_seed(raw_seed: Any) -> int:
    if raw_seed is None or raw_seed == "" or int(raw_seed) < 0:
        return random.randint(0, 2**31 - 1)
    return int(raw_seed) & 0x7FFFFFFF


def apply_pipeline_strategy(pipe: Any, device: str, strategy: str) -> None:
    """Place a standard DiffusionPipeline according to the planned memory strategy."""
    if strategy == STRATEGY_GPU:
        pipe.to(device)
    elif strategy == STRATEGY_MODEL_OFFLOAD:
        pipe.enable_model_cpu_offload(device=device)
    elif strategy == STRATEGY_SEQ_OFFLOAD:
        pipe.enable_sequential_cpu_offload(device=device)
    else:
        raise ValueError(f"Unsupported memory strategy: {strategy!r}")


@contextlib.contextmanager
def wrap_scheduler_step(
    scheduler: Any,
    total_steps: int,
    progress_cb: ProgressCallback | None,
    cancel_event: threading.Event | None,
    stage: str = "Denoising",
):
    """Wrap scheduler.step() to report per-step progress and support cancellation
    for pipelines without callback_on_step_end.
    """
    orig_step = scheduler.step
    state = {"step": 0}

    def wrapped_step(*args, **kwargs):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")
        out = orig_step(*args, **kwargs)
        state["step"] += 1
        if progress_cb is not None:
            progress_cb(state["step"], total_steps, stage)
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user")
        return out

    scheduler.step = wrapped_step
    try:
        yield
    finally:
        scheduler.step = orig_step


def make_step_callback(
    total_steps: int,
    progress_cb: ProgressCallback | None,
    cancel_event: threading.Event | None,
    stage: str = "Denoising",
):
    """Create a diffusers callback_on_step_end function that reports progress and honors cancel."""

    def _cb(pipe, step_idx, timestep, callback_kwargs):
        if progress_cb is not None:
            progress_cb(step_idx + 1, total_steps, stage)
        if cancel_event is not None and cancel_event.is_set():
            pipe._interrupt = True
            raise JobCancelledError("Job cancelled by user")
        return callback_kwargs

    return _cb


class BaseModelAdapter:
    key: str = ""
    name: str = ""
    modality: str = "image"  # image | video | music
    tasks: list[str] = ["text-to-image"]
    license: str = ""
    license_url: str = ""
    approx_size_gb: float = 0.0
    memory_profile: MemoryProfile = MemoryProfile(
        gpu_vram_gb=8.0,
        model_offload_vram_gb=6.0,
        model_offload_ram_gb=8.0,
        seq_offload_vram_gb=3.0,
        seq_offload_ram_gb=8.0,
    )
    uses_cuda: bool = True
    available: bool = True
    unavailable_reason: str = ""
    description: str = ""
    size_presets: list[dict[str, Any]] = []
    download_specs: list[RepoDownloadSpec] = []

    def __init__(self) -> None:
        self.pipe: Any = None
        self.loaded_device: str = "cuda:0"
        self.loaded_strategy: str = STRATEGY_GPU

    @property
    def min_vram_gb(self) -> float:
        return self.memory_profile.gpu_vram_gb

    def get_param_schema(self) -> list[ParamSpec]:
        return []

    def is_loaded(self) -> bool:
        return self.pipe is not None

    def is_downloaded(self) -> bool:
        if not self.available:
            return False
        if not self.download_specs:
            return True
        for spec in self.download_specs:
            for filename in spec.required_files:
                cached = try_to_load_from_cache(
                    repo_id=spec.repo_id,
                    filename=filename,
                    revision=spec.revision,
                )
                if not isinstance(cached, str) or not Path(cached).is_file():
                    return False
        return True

    def download(
        self,
        progress_cb: Callable[[str], None] | None = None,
        bytes_cb: Callable[[int], None] | None = None,
    ) -> None:
        if not self.available:
            raise RuntimeError(f"Model {self.key} is unavailable: {self.unavailable_reason}")

        tqdm_cls = None
        if bytes_cb is not None:
            from tqdm.auto import tqdm as _base_tqdm

            class _ByteTrackingTqdm(_base_tqdm):
                def update(self, n=1):
                    desc = str(getattr(self, "desc", "") or "").lower()
                    if self.unit == "B" and n and "reconstruct" not in desc:
                        try:
                            bytes_cb(int(n))
                        except Exception:
                            pass
                    return super().update(n)

            tqdm_cls = _ByteTrackingTqdm

        for spec in self.download_specs:
            if progress_cb:
                progress_cb(f"Downloading {spec.repo_id}...")
            dl_kwargs: dict[str, Any] = {
                "repo_id": spec.repo_id,
                "revision": spec.revision,
                "allow_patterns": spec.allow_patterns,
                "ignore_patterns": spec.ignore_patterns,
            }
            if tqdm_cls is not None:
                dl_kwargs["tqdm_class"] = tqdm_cls
            snapshot_download(**dl_kwargs)

    def load(
        self,
        *,
        device: str = "cuda:0",
        strategy: str = STRATEGY_GPU,
        options: dict[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError

    def unload(self) -> None:
        if self.pipe is not None:
            pipe = self.pipe
            self.pipe = None
            del pipe
        gc.collect()
        if self.uses_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass

    def run(
        self,
        params: dict[str, Any],
        output_path: Path,
        image: Image.Image | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[OutputFile, dict[str, Any]]:
        raise NotImplementedError

    def metadata(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "modality": self.modality,
            "tasks": list(self.tasks),
            "supports_image_edit": "image-edit" in self.tasks,
            "license": self.license,
            "license_url": self.license_url,
            "approx_size_gb": self.approx_size_gb,
            "min_vram_gb": self.min_vram_gb,
            "memory_profile": asdict(self.memory_profile),
            "available": self.available,
            "unavailable_reason": self.unavailable_reason,
            "description": self.description,
            "size_presets": list(self.size_presets),
            "params": [p.to_dict() for p in self.get_param_schema()],
            "repo_ids": [s.repo_id for s in self.download_specs],
        }


class UnavailableModelAdapter(BaseModelAdapter):
    """Static card-only entry for models that cannot run on CUDA in diffusers 0.43."""

    def __init__(
        self,
        *,
        key: str,
        name: str,
        modality: str,
        tasks: list[str],
        license: str,
        approx_size_gb: float,
        reason: str,
        description: str = "",
        license_url: str = "",
    ) -> None:
        super().__init__()
        self.key = key
        self.name = name
        self.modality = modality
        self.tasks = tasks
        self.license = license
        self.license_url = license_url
        self.approx_size_gb = approx_size_gb
        self.available = False
        self.unavailable_reason = reason
        self.description = description
