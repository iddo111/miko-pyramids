#!/bin/bash
# K2 AUTOSAVE/resume proof: SIGTERM mid-run, resume, SIGTERM again, resume to done.
cd ~/miko2
export PYTHONIOENCODING=utf-8
LOG=~/miko2/restart_proof.log
: > "$LOG"

echo "=== phase 1: fresh run, kill after 60s ===" >> "$LOG"
nohup nice -n 19 python3 door_search.py "Nitzhonot vs full-on psychedelic trance history" \
    --pages 14 --minutes 12 > run_k2_3.log 2>&1 < /dev/null &
sleep 8
R=$(ls -dt ~/miko2/runs/* | head -1)
echo "run_dir=$R" >> "$LOG"
sleep 52
PID=$(pgrep -f "python3 door_search.py" | head -1)
echo "kill1 pid=$PID" >> "$LOG"
kill -TERM "$PID"
sleep 5
pgrep -f "python3 door_search.py" >/dev/null && echo "ERROR: still alive after SIGTERM" >> "$LOG"
grep -c sigterm_saved "$R/journal.jsonl" >> "$LOG"

echo "=== phase 2: resume #1, kill after 60s ===" >> "$LOG"
nohup nice -n 19 python3 door_search.py --resume "$R" > run_k2_3r1.log 2>&1 < /dev/null &
sleep 60
PID=$(pgrep -f "python3 door_search.py" | head -1)
echo "kill2 pid=$PID" >> "$LOG"
kill -TERM "$PID"
sleep 5
pgrep -f "python3 door_search.py" >/dev/null && echo "ERROR: still alive after SIGTERM2" >> "$LOG"
echo "resume events so far:" >> "$LOG"
grep -c '"kind": "resume"' "$R/journal.jsonl" >> "$LOG"
echo "sigterm_saved count:" >> "$LOG"
grep -c sigterm_saved "$R/journal.jsonl" >> "$LOG"

echo "=== phase 3: resume #2, run to done ===" >> "$LOG"
nohup nice -n 19 python3 door_search.py --resume "$R" > run_k2_3r2.log 2>&1 < /dev/null &
for i in $(seq 1 60); do
    sleep 10
    pgrep -f "python3 door_search.py" >/dev/null || break
done
echo "final tail:" >> "$LOG"
tail -3 "$R/journal.jsonl" >> "$LOG"
echo "resume count: $(grep -c '"kind": "resume"' "$R/journal.jsonl")" >> "$LOG"
echo "sigterm_saved count: $(grep -c sigterm_saved "$R/journal.jsonl")" >> "$LOG"
echo "=== proof complete ===" >> "$LOG"
