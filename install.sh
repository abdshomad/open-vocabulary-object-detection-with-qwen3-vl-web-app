#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="${REPO_ROOT}/.venv"

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is not installed. See https://github.com/astral-sh/uv" >&2
  exit 1
fi

if [ ! -d "${VENV_PATH}" ]; then
  uv venv "${VENV_PATH}"
fi

# shellcheck source=/dev/null
source "${VENV_PATH}/bin/activate"

uv pip install --upgrade pip
uv pip install \
  pillow \
  opencv-python-headless \
  supervision==0.27.0rc6 \
  torch \
  transformers

  # google-colab \
