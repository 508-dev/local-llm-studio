#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TEMPLATE="${REPO_DIR}/contrib/systemd/local-llm-studio.service"
VENV_BIN="${REPO_DIR}/.venv/bin"

if [[ ! -f "${TEMPLATE}" ]]; then
  echo "Error: unit template not found at ${TEMPLATE}" >&2
  exit 1
fi

if [[ ! -x "${VENV_BIN}/local-llm-studio" ]]; then
  echo "Error: ${VENV_BIN}/local-llm-studio not found." >&2
  echo "Run 'uv sync --extra cu130' (or cu128 / cu126) inside ${REPO_DIR} first." >&2
  exit 1
fi

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
ENV_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/local-llm-studio"
UNIT_PATH="${UNIT_DIR}/local-llm-studio.service"

mkdir -p "${UNIT_DIR}" "${ENV_DIR}"

sed \
  -e "s|@REPO_DIR@|${REPO_DIR}|g" \
  -e "s|@VENV_BIN@|${VENV_BIN}|g" \
  "${TEMPLATE}" > "${UNIT_PATH}"

echo "Installed user unit: ${UNIT_PATH}"
if [[ ! -f "${ENV_DIR}/env" ]]; then
  echo "Tip: create ${ENV_DIR}/env with LLS_* overrides (for example LLS_PORT, LLS_OLLAMA_URL)."
fi

systemctl --user daemon-reload
systemctl --user enable --now local-llm-studio.service
systemctl --user status --no-pager local-llm-studio.service
