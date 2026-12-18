from __future__ import annotations

from local_llm_studio.gpu import resolve_target_gpu_uuid
from local_llm_studio.planner import (
    STRATEGY_GPU,
    STRATEGY_MODEL_OFFLOAD,
    STRATEGY_SEQ_OFFLOAD,
    MemoryProfile,
    plan_qwen_text_encoder,
    plan_strategy,
)

QWEN_PROFILE = MemoryProfile(
    gpu_vram_gb=22.2,
    model_offload_vram_gb=16.5,
    model_offload_ram_gb=34.0,
    seq_offload_vram_gb=9.0,
    seq_offload_ram_gb=18.0,
)

FLUX_PROFILE = MemoryProfile(
    gpu_vram_gb=22.8,
    model_offload_vram_gb=13.5,
    model_offload_ram_gb=22.0,
    seq_offload_vram_gb=4.5,
    seq_offload_ram_gb=22.0,
)


def test_auto_picks_gpu_when_plenty_vram():
    plan = plan_strategy(
        model_name="FLUX.3 Klein",
        profile=FLUX_PROFILE,
        free_vram_gb=28.0,
        avail_ram_gb=32.0,
        requested_mode="auto",
    )
    assert plan.ok is True
    assert plan.strategy == STRATEGY_GPU
    assert plan.label == "GPU"


def test_auto_falls_back_to_model_offload_on_16gb():
    plan = plan_strategy(
        model_name="FLUX.3 Klein",
        profile=FLUX_PROFILE,
        free_vram_gb=16.0,
        avail_ram_gb=32.0,
        requested_mode="auto",
    )
    assert plan.ok is True
    assert plan.strategy == STRATEGY_MODEL_OFFLOAD
    assert "offload" in plan.label


def test_auto_falls_back_to_sequential_offload_on_12gb():
    plan = plan_strategy(
        model_name="FLUX.3 Klein",
        profile=FLUX_PROFILE,
        free_vram_gb=12.0,
        avail_ram_gb=32.0,
        requested_mode="auto",
    )
    assert plan.ok is True
    assert plan.strategy == STRATEGY_SEQ_OFFLOAD
    assert "seq" in plan.label


def test_ram_check_blocks_offload_when_host_ram_low():
    # 16 GB VRAM fits Qwen model_offload VRAM (16.5?) — use 20 GB VRAM, but only 16 GB MemAvailable
    plan = plan_strategy(
        model_name="Qwen-Image 2.1 Turbo",
        profile=QWEN_PROFILE,
        free_vram_gb=20.0,
        avail_ram_gb=16.0,  # usable RAM = 12 GB (< 18 GB seq, < 34 GB model)
        ram_reserve_gb=4.0,
        requested_mode="auto",
        qwen_te_mode="auto",
    )
    assert plan.ok is False
    assert plan.strategy is None
    assert "RAM" in plan.reason


def test_vram_limit_caps_effective_vram():
    plan = plan_strategy(
        model_name="FLUX.3 Klein",
        profile=FLUX_PROFILE,
        free_vram_gb=30.0,
        avail_ram_gb=32.0,
        vram_limit_gb=12.0,
        requested_mode="auto",
    )
    assert plan.ok is True
    assert plan.strategy == STRATEGY_SEQ_OFFLOAD
    assert plan.usable_vram_gb == 11.0


def test_forced_gpu_fails_with_process_list_and_llm_hint():
    gpu_info = {
        "processes": [
            {"pid": 1234, "name": "llama-server", "used_mib": 19500.0},
            {"pid": 5678, "name": "Xorg", "used_mib": 400.0},
        ]
    }
    llm_srvs = [{"id": "llamacpp", "label": "llama.cpp", "any_loaded": True, "loaded": ["qwen-32b"]}]
    plan = plan_strategy(
        model_name="FLUX.3 Klein",
        profile=FLUX_PROFILE,
        free_vram_gb=10.0,
        avail_ram_gb=32.0,
        requested_mode="gpu",
        gpu_info=gpu_info,
        llm_servers=llm_srvs,
    )
    assert plan.ok is False
    assert "llama-server (PID 1234, 19500 MiB)" in plan.reason
    assert "llama.cpp (qwen-32b)" in plan.reason
    assert "LLS_OFFLOAD=auto" in plan.reason


def test_missing_nvidia_smi_proceeds_optimistically():
    plan = plan_strategy(
        model_name="DreamLite",
        profile=FLUX_PROFILE,
        free_vram_gb=None,
        avail_ram_gb=32.0,
        requested_mode="auto",
    )
    assert plan.ok is True
    assert plan.strategy == STRATEGY_GPU
    assert "unavailable" in plan.reason.lower()


def test_qwen_text_encoder_auto_precision():
    assert plan_qwen_text_encoder("auto", 40.0) == "bf16"
    assert plan_qwen_text_encoder("auto", 26.0) == "nf4"
    assert plan_qwen_text_encoder("auto", None) == "nf4"
    assert plan_qwen_text_encoder("int8", 12.0) == "int8"
    assert plan_qwen_text_encoder("bf16", 12.0) == "bf16"


def test_resolve_target_gpu_uuid_pci_order_and_cuda_visible_devices():
    fake_gpus = [
        {"index": "0", "uuid": "GPU-aaa", "pci_bus_id": "00000000:01:00.0", "name": "GPU A"},
        {"index": "1", "uuid": "GPU-bbb", "pci_bus_id": "00000000:05:00.0", "name": "GPU B"},
    ]
    assert resolve_target_gpu_uuid(0, "", fake_gpus) == ("GPU-aaa", None)
    assert resolve_target_gpu_uuid(1, "", fake_gpus) == ("GPU-bbb", None)
    assert resolve_target_gpu_uuid(0, "1", fake_gpus) == ("GPU-bbb", None)
    assert resolve_target_gpu_uuid(0, "GPU-bbb", fake_gpus) == ("GPU-bbb", None)
    uuid, err = resolve_target_gpu_uuid(1, "1", fake_gpus)
    assert uuid is None and err is not None
    uuid, err = resolve_target_gpu_uuid(0, "-1", fake_gpus)
    assert uuid is None and err is not None
