#!/usr/bin/env bash

set -euo pipefail

PIDS=$(pgrep -f "uvicorn main:app" || true)

if [ -z "$PIDS" ]; then
  echo "No running FastAPI server found."
  exit 0
fi

echo "Stopping FastAPI server (PIDs: $PIDS)"
kill $PIDS

sleep 1

if pgrep -f "uvicorn main:app" > /dev/null; then
  echo "Forcing termination..."
  pkill -9 -f "uvicorn main:app"
fi

echo "FastAPI server stopped."

