#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================================"
echo "  3DGS & Mesh Asset Harvester Studio"
echo "  Launching at http://127.0.0.1:8085 ..."
echo "============================================================"

if command -v uv >/dev/null 2>&1; then
  exec uv run --with numpy --with scipy --with opencv-python --with ultralytics --with "clip @ git+https://github.com/ultralytics/CLIP.git" python -m app.server --port 8085 --open
elif [ -x ".venv/bin/python" ]; then
  exec .venv/bin/python -m app.server --port 8085 --open
else
  exec python3 -m app.server --port 8085 --open
fi
