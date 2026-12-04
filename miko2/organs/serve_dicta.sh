#!/usr/bin/env bash
# לזכרה של עלמה ז"ל
# MIKO v2 language organ: DictaLM-3.0-24B-Thinking Q4_K_M via llama.cpp llama-server.
# Lane K4. eran3 only. nice 19. Port 8730 claimed in RAMCHAT 2026-09-25.
set -euo pipefail

GGUF="${1:-/home/eran3/models/miko-organs/DictaLM-3.0-24B-Thinking-GGUF/DictaLM-3.0-24B-Thinking-Q4_K_M.gguf}"
PORT="${2:-8730}"
BIN="$HOME/llama.cpp/build/bin/llama-server"
export LD_LIBRARY_PATH="$HOME/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"

# Hard rule 7: never starve the siblings - refuse to start under memory pressure.
AVAIL_GB=$(free -g | awk '/^Mem:/ {print $7}')
if [ "$AVAIL_GB" -lt 36 ]; then
  echo "REFUSED: only ${AVAIL_GB} GB available, need >= 36 (organ ~16 GB + 20 GB sibling floor)" >&2
  exit 1
fi

exec nice -n 19 "$BIN" \
  --model "$GGUF" \
  --host 0.0.0.0 --port "$PORT" \
  -ngl 99 --ctx-size 8192 \
  --flash-attn auto \
  --jinja
