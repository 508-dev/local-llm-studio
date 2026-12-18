# syntax=docker/dockerfile:1
FROM python:3.13-slim

ARG CUDA_EXTRA=cu130

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    HF_HOME=/cache/huggingface \
    LLS_DATA_DIR=/data \
    LLS_HOST=0.0.0.0 \
    LLS_PORT=7861

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg \
      libsndfile1 \
      libgl1 \
      libglib2.0-0 \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /usr/local/bin/uv

RUN useradd -m -u 10001 -s /bin/bash appuser \
    && mkdir -p /app /cache/huggingface /data \
    && chown -R appuser:appuser /app /cache /data

WORKDIR /app

COPY --chown=appuser:appuser pyproject.toml uv.lock README.md LICENSE ./
COPY --chown=appuser:appuser local_llm_studio ./local_llm_studio
COPY --chown=appuser:appuser static ./static

USER appuser

RUN uv sync --frozen --no-dev --extra "${CUDA_EXTRA}"

EXPOSE 7861

ENTRYPOINT [".venv/bin/local-llm-studio"]
