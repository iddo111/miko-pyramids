#!/bin/bash
# MIKO CLOUD: MIKO v4 (David 3 body, Tree-of-Life control, spiking link-ranker) born fresh on GitHub Actions.
# Separate from the PC and the fleet: own mind in ./state, own LLM (ollama, small model) on the runner.
# Iddo 05.12.2026 00:48: "מיקו חדש לגמרי, נוירוני, ארכיטקטורה דוד הכי חדשה, על ענן, נפרד" + "אתה יכול להשתמש בגיטאב".
set -u
ROOT=$(cd "$(dirname "$0")" && pwd)
export PYTHONIOENCODING=utf-8 TZ=Asia/Jerusalem MIKO_BRAIN=v2 MIKO_LLM_NOTHINK=1 MIKO_DAVID=1
export MIKO_STATE_DIR=$ROOT/state MIKO_GUARD_DIR=$ROOT/guard ETZMIND_PATH=$ROOT/david-minds ALMASAVE_DIR=$ROOT/david-infra
export MIKO_IGNORE_STOP=1 MIKO_FROZEN=0 MIKO_EXTRA_SEEDS=$ROOT/seeds.tsv
export MIKO_FLEET_NAME=gh-ollama MIKO_FLEET_URL=http://127.0.0.1:11434/v1/chat/completions MIKO_FLEET_MODEL=${MIKO_FLEET_MODEL:-qwen3:1.7b}
export MIKO_NO_DDG=1 MIKO_SCHOLAR_SEEDS=1 MIKO_WIKI_CAP=${MIKO_WIKI_CAP:-8} MIKO_DOMAIN_CAP=${MIKO_DOMAIN_CAP:-6}
# SMART (05.12.2026, Iddo "לעשות אותו חכם באמת"): papers are read one by one as their own sources, every kept
# sentence gets an evidence grade, its numbers are recomputed, and the facts are kept in state/kb between runs.
# All of it off: MIKO_SMART=0.  One part off: MIKO_WORKS=0  MIKO_KB=0  MIKO_SUGYA=0  MIKO_REFILL=0
export MIKO_SMART=${MIKO_SMART:-1}
mkdir -p "$ROOT/findings"
P=$ROOT/findings/progress.log
cd "$ROOT/miko2"
while IFS= read -r Q; do
  [ -z "$Q" ] && continue
  F=$ROOT/findings/$(date +%Y%m%d)-$(echo "$Q" | tr -c "a-zA-Z0-9" _ | cut -c1-60).txt
  echo "$(date -Is) START $Q" >> "$P"
  timeout $(( ${MINUTES:-25} * 60 + 300 )) python3 door_search.py --pages ${PAGES:-80} --minutes ${MINUTES:-25} --k-links 6 "$Q" > "$F" 2>&1
  echo "$(date -Is) DONE rc=$? $Q" >> "$P"
done < "${1:-$ROOT/topics.txt}"
