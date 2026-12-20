#!/usr/bin/env bash
# Start the Gradio demo from the repo root (so .env resolves).
#
#   scripts/run_demo.sh           start the demo
#   scripts/run_demo.sh --check   print the launch decisions and exit
#
# Two things this guards that have bitten before:
#  * Hugging Face Hub update checks cost a few seconds per start and need the network. When all
#    three models are already in the local cache they are skipped (HF_HUB_OFFLINE=1); when any
#    model is missing the launcher stays online, so a first run on a new machine still downloads.
#    Set HF_HUB_OFFLINE yourself to override either way.
#  * If port 7860 is taken, Gradio silently moves to 7861 and anything pointed at 7860 talks to
#    the old process (or nothing). This refuses to start instead.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
PORT="${GRADIO_SERVER_PORT:-7860}"

if [ -z "${HF_HUB_OFFLINE:-}" ]; then
  # Exit 0 only if config.json of all three configured models is in the local cache.
  if PYTHONPATH=src DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-unused-for-this-check}" "$PY" - <<'PYEOF'
import sys
from huggingface_hub import try_to_load_from_cache
from verirag.config import settings
missing = [m for m in (settings.embedding_model, settings.reranker_model, settings.nli_model)
           if not isinstance(try_to_load_from_cache(m, "config.json"), str)]
if missing:
    print("not cached: " + ", ".join(missing), file=sys.stderr)
sys.exit(1 if missing else 0)
PYEOF
  then
    export HF_HUB_OFFLINE=1
    echo "run_demo: all models cached -> HF_HUB_OFFLINE=1 (Hub update checks skipped)"
  else
    echo "run_demo: models not all cached -> staying online so the first run can download them"
  fi
else
  echo "run_demo: HF_HUB_OFFLINE=${HF_HUB_OFFLINE} (set by the caller)"
fi

if "$PY" -c "import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(('0.0.0.0', int(sys.argv[1])))" "$PORT" 2>/dev/null; then
  echo "run_demo: port ${PORT} is free"
else
  echo "run_demo: port ${PORT} is already in use; stop the other process first (lsof -nP -iTCP:${PORT} -sTCP:LISTEN)" >&2
  exit 3
fi

[ "${1:-}" = "--check" ] && exit 0
exec "$PY" space/app.py
