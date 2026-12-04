#!/usr/bin/env bash
# לזכרה של עלמה ז"ל
# MIKO v2 K4 — load + real-Hebrew proof on eran3. RUN ONLY AFTER SUPERVISOR GO.
# Starts the resident pack (8731) and the 24B manager (8730), runs organ_probe,
# then leaves the servers up (they are MIKO's organs; the 24B self-unloads
# after 10 min idle, the pack is resident <=6 GB).
set -uo pipefail
cd ~/miko/v2/miko2/organs
mkdir -p ~/miko/v2/runs

free -g | tee ~/miko/v2/runs/k4-freeg-at-load.txt

echo "== starting resident pack :8731 =="
tmux kill-session -t miko-organs 2>/dev/null || true
tmux new-session -d -s miko-organs \
  "PYTHONIOENCODING=utf-8 nice -n 19 ~/miko/venv/bin/python serve_pack.py --port 8731 2>&1 | tee ~/miko/v2/runs/organ-pack.log"

echo "== starting 24B manager :8730 =="
tmux kill-session -t miko-organ24 2>/dev/null || true
tmux new-session -d -s miko-organ24 \
  "PYTHONIOENCODING=utf-8 nice -n 19 ~/miko/venv/bin/python dictalm24d.py --port 8730 2>&1 | tee ~/miko/v2/runs/organ24.log"

echo "== waiting for pack (models loading) =="
for i in $(seq 1 60); do
  H=$(curl -s -m 5 http://127.0.0.1:8731/health || true)
  echo "$H" | grep -q '"ok": true' && break
  sleep 10
done
echo "$H" | python3 -m json.tool 2>/dev/null || echo "$H"

echo "== PROBE: resident pack, real Hebrew =="
PYTHONIOENCODING=utf-8 python3 organ_probe.py | tee ~/miko/v2/runs/k4-probe-pack.txt
PACK_RC=${PIPESTATUS[0]}

echo "== 24B manager health (honest state) =="
curl -s http://127.0.0.1:8730/health | python3 -m json.tool

echo "== PROBE: 24B on demand (loads only if >=35 GB avail; 10-min idle unload) =="
PYTHONIOENCODING=utf-8 python3 organ_probe.py --deep | tee ~/miko/v2/runs/k4-probe-deep.txt
DEEP_RC=${PIPESTATUS[0]}

echo "== idle-unload watch (up to 12 min; unload expected ~10 min after last 24B use) =="
for i in $(seq 1 36); do
  L=$(curl -s -m 5 http://127.0.0.1:8730/health | python3 -c "import sys,json;print(json.load(sys.stdin)['loaded'])" 2>/dev/null || echo "?")
  echo "watch $i: loaded=$L"
  [ "$L" = "False" ] && break
  sleep 20
done
curl -s http://127.0.0.1:8730/health | python3 -m json.tool | tee ~/miko/v2/runs/k4-organ24-final.txt
tail -20 ~/miko/v2/runs/organ24-events.jsonl 2>/dev/null

echo "K4-PROOF-DONE pack_rc=$PACK_RC deep_rc=$DEEP_RC"
