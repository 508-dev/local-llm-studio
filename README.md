# Local LLM Studio

A lightweight, self-hosted web UI and HTTP API for running modern local diffusion models—**image generation & editing**, **text-to-video**, and **text-to-music**—on workstations that share a GPU with local LLMs or a desktop.

- **0 MiB idle VRAM**: all PyTorch and CUDA work runs inside an isolated child worker that exits on idle timeout, manual **Release GPU**, or model switch—no lingering CUDA context.
- **Adaptive memory planning**: automatically selects full GPU, model CPU offload, or sequential CPU offload based on live free VRAM and host `MemAvailable` (runs all 5 bundled models from 12 GB to 48 GB+ NVIDIA GPUs).
- **Opt-in LLM-server coordination**: displays status chips for configured `llama.cpp` router or Ollama instances and offers one-click manual unload—never evicting running LLMs automatically.
- **Zero-build frontend**: vanilla HTML/CSS/ES modules, mobile-friendly layout, automatic light/dark mode, and a persistent gallery with sidecar metadata.

![Local LLM Studio web UI](docs/screenshot.png)

---

## Requirements

- **OS & GPU:** Linux with an **NVIDIA CUDA GPU** and `nvidia-smi` (12 GB VRAM minimum for all 5 models; 8 GB works for DreamLite, FLUX.3 Klein, and ACE-Step via offload). AMD ROCm and Apple Silicon (MPS) are untested.
- **Python:** 3.11–3.13 managed via [uv](https://docs.astral.sh/uv/).
- **Host RAM:** 16 GB minimum for small GPU-resident models; **32 GB recommended** when using CPU offloading on 12–24 GB GPUs.
- **Disk space:** Models are downloaded on demand into the standard Hugging Face cache (`HF_HOME`, default `~/.cache/huggingface/hub`). Downloading all 5 models takes **~77 GB** (~5–30 GB per model).

See [docs/hardware.md](docs/hardware.md) for measured 32 / 24 / 16 / 12 GB benchmarks and host RAM guidance.

---

## Quick Start (uv)

Clone the repository and install with the CUDA wheel extra matching your NVIDIA driver (`nvidia-smi` shows your driver version):

| Extra | PyTorch Build | NVIDIA Driver | Target GPUs |
|---|---|---|---|
| `cu130` **(default)** | `torch 2.14+cu130` | ≥ 580 | RTX 30 / 40 / 50 series (primary GPU-tested build) |
| `cu128` | `torch 2.11+cu128` | 570–579 | RTX 30 / 40 / 50 series (including RTX 50-series on 570-branch drivers) |
| `cu126` | `torch 2.14+cu126` | ≥ 560 | RTX 20 / 30 / 40 series (**no RTX 50-series / Blackwell support**) |
| `cpu` | `torch 2.16+cpu` | None | CI and non-GPU development |

```bash
git clone https://github.com/508-dev/local-llm-studio.git
cd local-llm-studio

# Install dependencies (cu130 is the default; use cu128 for drivers 570-579 or cu126 for >= 560 pre-Blackwell)
uv sync --extra cu130

# Start the server on http://127.0.0.1:7861 (--no-sync preserves your chosen CUDA extra)
uv run --no-sync local-llm-studio
```

Open **http://127.0.0.1:7861**, pick a model, click **Download**, and generate. Outputs and JSON metadata sidecars are stored in `${XDG_DATA_HOME:-~/.local/share}/local-llm-studio/outputs/`.

### Running as a systemd User Service

```bash
# Optional: create ~/.config/local-llm-studio/env with any LLS_* overrides
mkdir -p ~/.config/local-llm-studio
cat <<'EOF' > ~/.config/local-llm-studio/env
LLS_PORT=7861
LLS_IDLE_UNLOAD_S=300
# Optional LLM server status & manual unload buttons:
# LLS_LLAMACPP_ROUTER_URLS=http://127.0.0.1:8090
# LLS_OLLAMA_URL=http://127.0.0.1:11434
EOF

./scripts/install-service.sh
```

The script writes `~/.config/systemd/user/local-llm-studio.service` pointing to your checkout and `.venv/bin/local-llm-studio`, reloads systemd, and enables the service.

---

## Docker

The container image does **not** bake in any model weights; mount volumes for both the Hugging Face cache and output data directory. Requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on the host.

```bash
# Build and start (defaults to CUDA_EXTRA=cu130; override with --build-arg CUDA_EXTRA=cu128|cu126)
docker compose up --build -d
```

See [compose.yaml](compose.yaml) for volume mounts (`hf_cache`, `lls_data`) and optional `LLS_*` environment variables.

---

## Remote Access & Security

Local LLM Studio binds to `127.0.0.1:7861` by default. **Do not expose it directly to the public internet.**

### Recommended: Tailscale `serve` (Tailnet-Only HTTPS)

```bash
tailscale serve --bg --https=8444 http://127.0.0.1:7861
```

Access the UI privately from any device on your tailnet at `https://<your-tailnet-hostname>:8444` (from `tailscale status`). Never use `tailscale funnel` for this service.

### Reverse Proxy or LAN Access (`LLS_AUTH_TOKEN`)

If you bind to a non-loopback address (`LLS_HOST=0.0.0.0`) or sit behind a reverse proxy without upstream authentication, set `LLS_AUTH_TOKEN`:

```bash
LLS_HOST=0.0.0.0 LLS_AUTH_TOKEN="$(openssl rand -hex 24)" uv run --no-sync local-llm-studio
```

- Browser clients are redirected to `/login` and receive an `HttpOnly`, `SameSite=Lax` session cookie.
- API clients authenticate with `Authorization: Bearer <token>`.
- Starting on a non-loopback address without `LLS_AUTH_TOKEN` logs a prominent startup warning.

---

## Models

Models are downloaded on demand from Hugging Face and stored in `HF_HOME`.

| Model | Task(s) | Disk | VRAM (`gpu` / `model_offload` / `seq_offload`) | License |
|---|---|---:|---|---|
| **DreamLite mobile** | Text-to-image, image edit | ~4.7 GB | 7.0 / 5.5 / 2.5 GB | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (**non-commercial**) |
| **FLUX.3 Klein** | Text-to-image, image edit | ~18.9 GB | 24.0 / 13.0 / 3.5 GB | [FLUX Kommunity](https://huggingface.co/unsloth/flux-3-image-klein/blob/main/LICENSE.md) |
| **Qwen-Image 2.1 Turbo** | Text-to-image, image edit | ~30.2 GB | 22.2\* / 16.5 / 8.5 GB | [Qwen Research](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE) (**non-commercial**) |
| **Wan 2.1 T2V 1.3B** | Text-to-video (832×480 @ 16 fps) | ~12.5 GB | 25.5 / 14.0 / 10.5 GB | [Apache 2.0](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) (optional [CausVid LoRA](https://huggingface.co/Kijai/WanVideo_comfy) is **non-commercial**) |
| **ACE-Step 1.5 XL Turbo** | Text-to-music (48 kHz stereo WAV) | ~10.3 GB | 14.4 / 9.5 / 3.5 GB | [MIT](https://huggingface.co/ACE-Music/acestep-v15-xl-turbo-diffusers) |

\* Qwen-Image 2.1 Turbo uses a 4-bit NF4 text encoder below 36 GB usable VRAM (upgrading automatically to `bf16` on ≥ 36 GB usable VRAM). Large sizes or a busy GPU fall back to tiled VAE decode, which can show faint seams; normal headroom decodes without tiling.

**Non-commercial notice:** Three included model options carry non-commercial restrictions: **DreamLite mobile** (CC BY-NC 4.0), **Qwen-Image 2.1 Turbo** (Qwen Research License), and the optional **CausVid fast LoRA** toggle on Wan 2.1. Base Wan 2.1 1.3B (without CausVid) and ACE-Step 1.5 XL Turbo are permissively licensed (Apache 2.0 / MIT). Review each model's linked license before use.

---

## Configuration (`LLS_*` Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `LLS_HOST` | `127.0.0.1` | Bind address for the HTTP server. |
| `LLS_PORT` | `7861` | Listen port. |
| `LLS_DATA_DIR` | `${XDG_DATA_HOME:-~/.local/share}/local-llm-studio` | Directory for generated media and sidecar JSON files (`<dir>/outputs/`). |
| `LLS_IDLE_UNLOAD_S` | `300` | Seconds of inactivity before the worker child exits to release all VRAM (`0` disables auto-unload). |
| `LLS_MIN_FREE_GB` | `20.0` | Disk space floor (GB); refuses model downloads that would leave less free space. |
| `LLS_CUDA_DEVICE` | `0` | GPU index among visible devices (honors `CUDA_VISIBLE_DEVICES` with `CUDA_DEVICE_ORDER=PCI_BUS_ID`). |
| `LLS_OFFLOAD` | `auto` | Global memory strategy: `auto`, `gpu`, `model`, or `sequential`. |
| `LLS_OFFLOAD_<MODEL_KEY>` | *(unset)* | Per-model strategy override (e.g. `LLS_OFFLOAD_QWEN_IMAGE_2_1_TURBO=sequential`, `LLS_OFFLOAD_FLUX_3_KLEIN=model`). |
| `LLS_VRAM_RESERVE_GB` | `1.0` | Free VRAM margin kept aside by the strategy planner. |
| `LLS_RAM_RESERVE_GB` | `4.0` | Free host RAM margin (`MemAvailable`) kept aside before enabling CPU offload. |
| `LLS_QWEN_TEXT_ENCODER` | `auto` | Qwen-Image 2.1 text encoder precision: `auto` (`bf16` when ≥ 36 GB usable VRAM, else `nf4`), `bf16`, `int8`, or `nf4`. |
| `LLS_VRAM_LIMIT_GB` | *(unset)* | Optional debug cap enforcing `torch.cuda.set_per_process_memory_fraction()` to simulate a smaller GPU. |
| `LLS_MIN_VRAM_GB` | *(unset)* | Optional global minimum free VRAM floor (GB) for GPU-resident mode. |
| `LLS_LLAMACPP_ROUTER_URLS` | *(unset)* | Comma-separated `llama.cpp` router base URLs (uses `GET /models` and manual `POST /models/unload`). |
| `LLS_OLLAMA_URL` | *(unset)* | Optional Ollama base URL (uses `GET /api/ps` and manual `POST /api/generate` with `keep_alive: 0`). |
| `LLS_AUTH_TOKEN` | *(unset)* | Optional shared secret enabling `/login` cookie auth and `Authorization: Bearer` protection. |
| `LLS_MAX_UPLOAD_MB` | `20` | Maximum uploaded input image size (MB) for image editing. |
| `LLS_MAX_IMAGE_PIXELS` | `16777216` | Maximum decoded input image pixel count (default 16 MP). |
| `LLS_ENABLE_FAKE_MODEL` | `0` | Test-only flag (`1`) enabling a CPU-only solid-color PNG adapter for CI without a GPU. |

Standard Hugging Face variables (`HF_HOME`, `HF_TOKEN`) are also respected.

---

## GPU-Sharing Behaviour

- **Zero idle footprint:** When no model is loaded, the parent server holds **0 MiB** in `nvidia-smi --query-compute-apps`. Click **Release GPU** in the status bar at any time, or let `LLS_IDLE_UNLOAD_S` reclaim the GPU automatically.
- **No surprise evictions:** External LLM servers configured via `LLS_LLAMACPP_ROUTER_URLS` or `LLS_OLLAMA_URL` are **never** unloaded automatically. If free VRAM is too low for a job, the error reports the top VRAM-holding processes and offers an explicit manual **Unload & retry** button for configured servers.
- **Single FIFO queue:** Jobs execute one at a time on the selected GPU with live per-step progress, ETA, and mid-job cancellation.

---

## Troubleshooting

- **Job refused with "Insufficient memory":** Check which processes hold GPU memory in the error message (desktop compositor, running LLM, browser hardware acceleration). Free VRAM, click **Unload** on a configured LLM server, or ensure `LLS_OFFLOAD=auto` (or `sequential`) is set. If host RAM is listed as the blocker, close memory-heavy apps or sleeping CPU-offloaded LLMs.
- **Driver / CUDA version mismatch:** If PyTorch reports an unsupported driver or CUDA error, re-sync with a wheel extra matching your driver (`uv sync --extra cu128` for drivers 570–579 including RTX 50-series, or `uv sync --extra cu126` for drivers ≥ 560 on pre-Blackwell RTX 20/30/40 cards).
- **Worker killed (`WORKER_KILLED`):** Usually indicates Linux's OOM killer terminated the child process under low host RAM. The server stays healthy; raise `LLS_RAM_RESERVE_GB` or free system RAM before retrying.
- **`nvidia-smi` unavailable:** GPU metrics show `VRAM: unknown` and the planner falls back to optimistic execution while PyTorch tracks runtime peak VRAM.

---

## Limitations

- **Models currently unavailable in `diffusers 0.43` / CUDA** (shown as informational cards in the UI):
  - **Ideogram 4.6** — requires unmerged diffusers PR [#15602](https://github.com/huggingface/diffusers/pull/15602) (and gated non-commercial weights).
  - **Kandinsky ImageSR 2.0** — 2×/4× super-resolution requires unmerged diffusers PR [#15451](https://github.com/huggingface/diffusers/pull/15451).
  - **Bonsai Image** — ships MLX 2-bit weights for Apple Silicon only; no CUDA inference path.
- **Platform support:** Tested on Linux + NVIDIA CUDA. AMD ROCm, Apple Silicon MPS, and native Windows are untested.
- **Qwen-Image VAE tiling:** Large sizes or a busy GPU fall back to tiled decode, which can show faint seams.

---

## Documentation & License

- [Hardware Compatibility & Benchmarks](docs/hardware.md)
- [Architecture](docs/architecture.md)
- [Adding a Model](docs/adding-a-model.md)

Licensed under the **GNU Affero General Public License v3.0** ([LICENSE](LICENSE)). Individual model weights are downloaded from Hugging Face under their respective upstream licenses.
