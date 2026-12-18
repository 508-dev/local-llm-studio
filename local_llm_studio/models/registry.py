from __future__ import annotations

from ..config import Settings, settings
from .acestep import AceStepAdapter
from .base import BaseModelAdapter, UnavailableModelAdapter
from .dreamlite import DreamLiteAdapter
from .fake import FakeTestAdapter
from .flux3 import Flux3KleinAdapter
from .qwen_image import QwenImage21TurboAdapter
from .wan import Wan21Adapter


def build_registry(cfg: Settings | None = None) -> dict[str, BaseModelAdapter]:
    active_cfg = cfg or settings
    adapters: list[BaseModelAdapter] = [
        DreamLiteAdapter(),
        Flux3KleinAdapter(),
        QwenImage21TurboAdapter(),
        Wan21Adapter(),
        AceStepAdapter(),
        UnavailableModelAdapter(
            key="ideogram-4.6",
            name="Ideogram 4.6",
            modality="image",
            tasks=["text-to-image"],
            license="Non-commercial (gated)",
            approx_size_gb=12.0,
            reason=(
                "Ideogram46Pipeline is in diffusers main, not 0.43; loading "
                "ideogram-ai/Ideogram-4.6-dev-nf4 requires unmerged diffusers PR #15602 "
                "(also gated and non-commercial)."
            ),
            description="High-typography text-to-image model (pending diffusers support).",
        ),
        UnavailableModelAdapter(
            key="kandinsky-imagesr-2.0",
            name="Kandinsky ImageSR 2.0",
            modality="image",
            tasks=["upscale"],
            license="Apache 2.0",
            approx_size_gb=6.0,
            reason="2×/4× super-resolution pipeline requires unmerged diffusers PR #15451.",
            description="2×/4× image upscaler (pending diffusers support).",
        ),
        UnavailableModelAdapter(
            key="bonsai-image",
            name="Bonsai Image",
            modality="image",
            tasks=["text-to-image"],
            license="Research",
            approx_size_gb=2.0,
            reason="Ships only MLX 2-bit weights for Apple Silicon; no CUDA inference path.",
            description="Compact MLX-only image model.",
        ),
    ]
    if active_cfg.enable_fake_model:
        adapters.insert(0, FakeTestAdapter())
    return {adapter.key: adapter for adapter in adapters}


REGISTRY: dict[str, BaseModelAdapter] = build_registry()


def get_adapter(key: str, registry: dict[str, BaseModelAdapter] | None = None) -> BaseModelAdapter | None:
    return (REGISTRY if registry is None else registry).get(key)


def list_adapters(registry: dict[str, BaseModelAdapter] | None = None) -> list[BaseModelAdapter]:
    return list((REGISTRY if registry is None else registry).values())
