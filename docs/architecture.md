# Architecture

Local LLM Studio is split into a **CUDA-free parent web server** and an **isolated model worker child process**. This separation exists so the application holds **0 MiB of VRAM when idle** and survives GPU crashes or OOM kills cleanly.

## Process Isolation (0 MiB Idle VRAM)

PyTorch creates a persistent CUDA context (~500–800 MiB) on first GPU use that cannot be released until the OS process exits. On a shared workstation running local LLMs, desktop compositors, or training jobs, keeping a zombie CUDA context alive blocks other workloads and wastes headroom.

```
┌──────────────────────────────────────────────────────────┐
│ Parent process (local_llm_studio.server)                 │
│  • FastAPI HTTP API + static frontend                    │
│  • FIFO job queue + DownloadManager                      │
│  • GPU telemetry via nvidia-smi XML (never imports torch)│
│  • Opt-in external LLM server status / manual unload     │
│  • Strategy planner (VRAM + host RAM check)              │
└─────────────────────────┬────────────────────────────────┘
                          │ JSON-lines over OS pipes
                          │ (cmd_fd -> child, evt_fd -> parent)
                          ▼
┌──────────────────────────────────────────────────────────┐
│ Child process (local_llm_studio.gpu_child)               │
│  • Sets CUDA_DEVICE_ORDER=PCI_BUS_ID                     │
│  • Raises /proc/self/oom_score_adj to 800                │
│  • Imports torch/diffusers, loads exactly one model      │
│  • Streams step progress, peak VRAM, and peak RSS        │
│  • Exits on idle timeout, Release GPU, model switch,     │
│    CUDA OOM, or cancel timeout -> 0 MiB VRAM             │
└──────────────────────────────────────────────────────────┘
```

### Failure and Cancellation Handling
- **Warm reuse**: consecutive jobs on the same model reuse the live child process (`cold_load_s = 0`).
- **Idle unload**: after `LLS_IDLE_UNLOAD_S` seconds (default `300`) with an empty queue, the parent sends `shutdown` and reaps the child.
- **Model switch**: before loading a different model, the parent stops the old child so the previous model's weights and CUDA context are completely freed before the next model is planned and loaded.
- **Cancellation**: the parent sends a `cancel` command; the child sets a `threading.Event` checked inside diffusers `callback_on_step_end` (or a `scheduler.step` wrapper for pipelines without step callbacks). If the child does not exit the step within 15 seconds, the parent sends `SIGKILL`, marks the job cancelled, and stays ready for the next job.
- **Crash / OOM recovery**: because the child sets `oom_score_adj=800`, Linux targets it before the parent server under host memory pressure. If the child dies from `SIGKILL`, segfault, or `CUDA_OOM`, the parent fails only the active job with a clear error (`WORKER_KILLED`, `WORKER_CRASHED`, or `CUDA_OOM`) and spawns a fresh child on the next request.

## Device Selection

To guarantee the parent's `nvidia-smi` telemetry and the child's `torch.device` refer to the **same physical GPU** on multi-GPU hosts:

1. The child always sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
2. `local_llm_studio/gpu.py` enumerates GPUs sorted by `pci.bus_id`, applies any `CUDA_VISIBLE_DEVICES` mask (by index or UUID), selects index `LLS_CUDA_DEVICE` (default `0`), and queries `nvidia-smi -i <UUID> -q -x`.
3. Every adapter receives a single resolved `device` string (e.g. `cuda:0`) rather than hardcoding `"cuda"`.
4. If `nvidia-smi` is missing, telemetry degrades gracefully to `"unknown"` and the planner proceeds optimistically while letting PyTorch report runtime peak VRAM.

## Memory Strategy Planner

Before spawning a worker child, `local_llm_studio/planner.py` evaluates each adapter's declared `MemoryProfile`:

- `gpu`: full pipeline resident on GPU (fastest).
- `model_offload`: component-level CPU↔GPU shuttling via `enable_model_cpu_offload()` (or Accelerate `cpu_offload_with_hook` for modular pipelines).
- `sequential_offload`: layer-by-layer CPU↔GPU streaming via `enable_sequential_cpu_offload()` / `accelerate.cpu_offload`. Slowest, lowest VRAM.

Under `LLS_OFFLOAD=auto` (default), the planner computes:

```
effective_free_vram = min(real_free_vram_gb, LLS_VRAM_LIMIT_GB)   # if limit is set
usable_vram         = max(0, effective_free_vram - LLS_VRAM_RESERVE_GB)
usable_ram          = max(0, MemAvailable_gb - LLS_RAM_RESERVE_GB)
```

It picks the fastest strategy that fits **both** `usable_vram` and (for offload modes) `usable_ram`. Checking host RAM from `/proc/meminfo` prevents Linux OOM kills when offloading large bf16 pipelines on systems with limited RAM. If no strategy fits, the job fails immediately with an actionable message listing required vs available memory, the top VRAM-holding processes from `nvidia-smi`, and configured LLM servers (if any).

Users can override the policy globally (`LLS_OFFLOAD=gpu|model|sequential`) or per model (`LLS_OFFLOAD_<MODEL_KEY>`).

## Qwen-Image Precision & Adaptive Decode-Time VAE Tiling

`Qwen-Image 2.1 Turbo` combines a ~14.2 GB bf16 diffusion transformer with a ~17.5 GB Qwen3-VL text encoder and a high-activation VAE:

- **Text encoder precision (`LLS_QWEN_TEXT_ENCODER=auto|bf16|int8|nf4`)**: in `auto` mode, `bf16` is selected only when usable VRAM is ≥ 36 GB (48 GB+ GPUs); otherwise `nf4` (bitsandbytes 4-bit NF4 double-quant, ~6 GB) is used. In `sequential_offload`, the NF4 text encoder stays on GPU while the transformer and VAE offload sequentially, keeping host RAM under ~18 GB instead of ~33 GB.
- **Adaptive VAE tiling**: `AutoencoderKLQwenImage21` tiled decoding can produce faint 1-pixel vertical seams along tile boundaries. Instead of forcing tiling globally, the adapter wraps `pipe.vae.decode` to inspect live VRAM headroom (`torch.cuda.mem_get_info()` + PyTorch reserved-but-unallocated memory, capped by `LLS_VRAM_LIMIT_GB` when set) right before decode. If headroom covers the scaled non-tiled activation cost (`5.75 GiB × (pixels / 1024²) + 0.75 GiB` margin), it decodes **without tiling**. Otherwise it enables tiling for that decode call only. If a non-tiled decode still hits `CUDA OOM`, it clears cache and retries once with tiling. Each output sidecar records `vae_tiling: true|false`.

## Storage and Privacy

Outputs and JSON sidecars are written under `LLS_DATA_DIR/outputs/YYYY-MM-DD/<job_id>.<ext|json>` (default `${XDG_DATA_HOME:-~/.local/share}/local-llm-studio`). All API responses strip absolute host paths (`resolve_output_file` validates strict `YYYY-MM-DD` date strings and safe filenames against path traversal).
