#!/usr/bin/env bash

set -euo pipefail

REPO_DIR="/home/aiserver/LABS/KARUNG-COUNTING/karung-counting-from-colab"

cd "${REPO_DIR}"

if [ -f ".env" ]; then
  set -a
  source ".env"
  set +a
fi

if [ ! -d ".venv" ]; then
  uv venv .venv
fi

source .venv/bin/activate

uv pip install fastapi uvicorn supervision transformers pillow torch python-multipart --upgrade

PORT="${PORT:-8000}"
echo "Starting FastAPI server on port ${PORT}"

exec uv run uvicorn main:app --host 0.0.0.0 --port "${PORT}"

