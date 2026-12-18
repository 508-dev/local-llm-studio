# Hardware Compatibility & Memory Guide

Local LLM Studio automatically picks the fastest execution strategy that fits your available GPU VRAM and host RAM (`LLS_OFFLOAD=auto`):

- **`gpu`**: entire pipeline resident on GPU (fastest).
- **`model_offload`**: component-level CPU↔GPU shuttling (moderate slowdown; requires host RAM for offloaded weights).
- **`sequential_offload`**: layer-by-layer CPU↔GPU streaming (slowest, lowest VRAM; still requires host RAM for offloaded weights).

## What Runs on My GPU?

### Reference Measurements (32 GB / Simulated 24, 16, and 12 GB)

All 24, 16, and 12 GB measurements were collected on reference hardware (**NVIDIA RTX 5090 32 GB**, 64 GB DDR5 host RAM) using `LLS_VRAM_LIMIT_GB=24|16|12` (which enforces `torch.cuda.set_per_process_memory_fraction()` in the child worker and caps the strategy planner to `min(real_free, limit)` minus the default 1.0 GB `LLS_VRAM_RESERVE_GB`).

Standard workloads measured:
- **DreamLite mobile**: 1024×1024, 4 steps
- **ACE-Step 1.5 XL Turbo**: 15s stereo 48 kHz WAV, 8 steps
- **Wan 2.1 T2V 1.3B**: 832×480, 33 frames (~2.1s @ 16 fps), CausVid LoRA 8 steps
- **FLUX.3 Klein**: 1024×1024, 16 steps
- **Qwen-Image 2.1 Turbo**: 1024×1024, 8 steps, NF4 text encoder (`auto`), adaptive VAE tiling

*Peak VRAM is shown as `torch allocated / nvidia-smi process peak` (the difference is PyTorch's caching allocator + ~0.7 GB CUDA context). Peak RAM is child process `ru_maxrss`.*

| Model | 32 GB (Ref: RTX 5090) | 24 GB (`LLS_VRAM_LIMIT_GB=24`) | 16 GB (`LLS_VRAM_LIMIT_GB=16`) | 12 GB (`LLS_VRAM_LIMIT_GB=12`) | 8 GB (Expected) |
|---|---|---|---|---|---|
| **DreamLite mobile** | **Pass** (`gpu`)<br>1.8s · 5.4 / 6.5 GB VRAM · 5.1 GB RAM | **Pass** (`gpu`)<br>1.6s · 5.4 / 6.5 GB VRAM · 5.1 GB RAM | **Pass** (`gpu`)<br>1.6s · 5.4 / 6.5 GB VRAM · 5.1 GB RAM | **Pass** (`gpu`)<br>1.5s · 5.4 / 6.5 GB VRAM · 5.1 GB RAM | Expected to **Pass** (`model_offload` or `gpu` at 512²; ~5.5 GB VRAM, ~6.5 GB RAM) |
| **ACE-Step 1.5 XL Turbo** | **Pass** (`gpu`)<br>1.8s · 12.0 / 13.4 GB VRAM · 8.5 GB RAM | **Pass** (`gpu`)<br>1.8s · 12.0 / 13.4 GB VRAM · 8.8 GB RAM | **Pass** (`gpu`)<br>1.6s · 12.0 / 13.4 GB VRAM · 8.8 GB RAM | **Pass** (`model_offload`)<br>8.6s · 7.9 / 8.5 GB VRAM · 12.5 GB RAM | Expected to **Pass** (`sequential_offload`; ~3.5 GB VRAM, ~13 GB RAM; slower) |
| **Wan 2.1 T2V 1.3B**<br>*(CausVid LoRA, 8 steps, 33 frames @ 832×480)*\*\*\* | **Pass** (`gpu`)<br>8.6s · 21.8 / 26.2 GB VRAM · 23.1 GB RAM | **Pass** (`model_offload`)<br>14.0s · 10.7 / 13.1 GB VRAM · 23.3 GB RAM | **Pass** (`model_offload`)<br>13.5s · 10.7 / 13.1 GB VRAM · 24.7 GB RAM | **Pass** (`sequential_offload`)<br>15.5s · 8.0 / 10.4 GB VRAM · 23.2 GB RAM | **Not expected to fit** (requires ~10.4 GB peak VRAM even under sequential offload; needs ≥ 12 GB VRAM and ≥ 32 GB RAM) |
| **FLUX.3 Klein** | **Pass** (`gpu`)<br>5.9s · 21.2 / 24.3 GB VRAM · 10.3 GB RAM | **Pass** (`model_offload`)<br>19.2s · 11.0 / 12.2 GB VRAM · 20.9 GB RAM | **Pass** (`model_offload`)<br>19.5s · 11.0 / 12.2 GB VRAM · 20.9 GB RAM | **Pass** (`sequential_offload`)<br>20.1s · 2.4 / 2.1 GB VRAM · 17.5 GB RAM | Expected to **Pass** (`sequential_offload`; ~2.4 GB VRAM, ~18 GB RAM; requires ≥ 24–32 GB host RAM) |
| **Qwen-Image 2.1 Turbo** | **Pass** (`gpu`)<br>6.0s · 20.5 / 21.3 GB VRAM · 17.4 GB RAM\* | **Pass** (`gpu`)<br>5.5s · 20.5 / 21.3 GB VRAM · 15.1 GB RAM\* | **Pass** (`sequential_offload`)<br>19.3s · 12.6 / 12.1 GB VRAM · 15.8 GB RAM\*\* | **Pass** (`sequential_offload`)<br>18.6s · 6.6 / 7.3 GB VRAM · 17.4 GB RAM\* | **Tight / borderline** (`sequential_offload` peaked at 7.3 GB `nvidia-smi` with tiled VAE; likely OOMs if a desktop compositor shares the 8 GB card) |

\* Adaptive VAE tiling engaged (`vae_tiling: true`) because live decode headroom was under 6.5 GB (5.75 GB non-tiled activation + 0.75 GB margin).  
\*\* At 16 GB in `sequential_offload`, offloading the transformer before VAE decode left enough headroom for non-tiled decode (`vae_tiling: false`). On a 32 GB GPU with ~27+ GB completely free (no other GPU processes), full `gpu` mode also decodes non-tiled (`~26.1 GB` peak VRAM).  
\*\*\* Wan 2.1 timings in the table above use **CausVid LoRA fast mode** (8 steps, CFG 1.0, 33 frames @ 832×480) consistently across all columns. Without CausVid (**base mode**: 30 steps, CFG 5.0, 33 frames @ 832×480), generation takes **43.5s** on the 32 GB reference GPU with the same VRAM/RAM footprint.

> **Note on timings:** Simulated 12/16/24 GB runs still execute on the reference RTX 5090's compute cores and PCIe Gen 5 link. On older PCIe Gen 3/4 GPUs (e.g. RTX 3060 / 3090 / 4060 Ti), generation times — especially under `model_offload` and `sequential_offload` — will be proportionally longer, while the VRAM and host RAM footprints remain comparable.

## Host RAM Requirements

CPU offloading moves weights between system RAM and GPU VRAM. Local LLM Studio checks `MemAvailable` from `/proc/meminfo` (minus `LLS_RAM_RESERVE_GB`, default `4.0` GB) before allowing offload so your system is not OOM-killed:

| Host RAM | Recommended Workload |
|---|---|
| **16 GB RAM** | DreamLite (`gpu`), ACE-Step (`gpu` on 16+ GB VRAM). Larger offloaded models (FLUX.3 Klein, Qwen-Image, Wan 2.1) will be blocked if `MemAvailable` is below their offload RAM floor. |
| **32 GB RAM** | All 5 models work across 12 / 16 / 24 / 32 GB GPUs (keep memory-heavy desktop apps closed when running Wan 2.1 offload, which peaks at ~23–25 GB RSS). |
| **48–64+ GB RAM** | Comfortable headroom for all 5 models alongside sleeping or CPU-offloaded LLMs. |

## 48 GB+ GPUs (Qwen-Image bf16 Text Encoder)

By default, `LLS_QWEN_TEXT_ENCODER=auto` uses a 4-bit NF4 text encoder (~6 GB) when usable VRAM is under 36 GB, and automatically upgrades to full `bf16` (~17.5 GB text encoder + ~14.2 GB transformer + VAE) when usable VRAM is ≥ 36 GB (RTX 6000 Ada, RTX PRO 6000, A6000, etc.). You can also force `LLS_QWEN_TEXT_ENCODER=bf16|int8|nf4`.

## CUDA Wheel Variants & Driver Requirements

Choose the PyTorch extra that matches your installed NVIDIA driver (`nvidia-smi` top-right):

| Extra | PyTorch Wheel | Minimum Linux Driver | Supported GPUs |
|---|---|---|---|
| `--extra cu130` **(default)** | `torch 2.14+cu130` | **≥ 580** | RTX 30 / 40 / 50 series (Ampere, Ada, Blackwell; primary GPU-tested build) |
| `--extra cu128` | `torch 2.11+cu128` | **570–579** | RTX 30 / 40 / 50 series (including Blackwell on older 570-branch drivers) |
| `--extra cu126` | `torch 2.14+cu126` | **≥ 560** | RTX 20 / 30 / 40 series (**no RTX 50-series / Blackwell support**) |
| `--extra cpu` | `torch 2.16+cpu` | None | CI and non-GPU development only |

## Platform Support

- **Supported:** Linux with NVIDIA CUDA GPUs and `nvidia-smi`.
- **Untested / unsupported:** AMD ROCm, Apple Silicon (MPS), Windows native (WSL2 with NVIDIA CUDA passthrough should work similarly to Linux). If `nvidia-smi` is absent, GPU telemetry shows `unknown` rather than crashing.
