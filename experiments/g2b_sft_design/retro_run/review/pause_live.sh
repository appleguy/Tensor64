#!/bin/bash
# WRX80: stop the live retro run at its first resumable latest.pt at step >= MIN and freeze a copy for review_checkpoint.sh.
# usage (from the Mac): ssh wrx80 bash -s MIN LABEL < pause_live.sh     e.g. 7632 1B (first ckpt_step at or past 1B tokens)
# A run launched with --pause-file (resume_live.sh) pauses gracefully via PAUSE; the original launch has none, so it is
# stopped with SIGTERM right after the "[ckpt] latest.pt step N" line (saves every 20 min; at most one step is redone).
set -euo pipefail
MIN=$1 LABEL=$2
E=/srv/wrx-windows/E/Tensor64; SAVE=$E/b-913l8-retro-run; LOG=/srv/wrx-windows/T/Tensor64/b-913l8-retro/run_retro.log
PAT="train_t64cs_retro.py --data-dir /srv/wrx-windows/T/Tensor64/b-913l8-retro/mix --save-dir $SAVE"
PID=$(pgrep -f "$PAT" | head -1) || { echo "live run not running"; exit 1; }
if tr '\0' ' ' < /proc/$PID/cmdline | grep -q -- '--pause-file'; then
  until [ "$(tail -1 $SAVE/progress.jsonl | python3 -c 'import json,sys; print(json.load(sys.stdin)["step"])')" -ge "$MIN" ]; do sleep 60; done
  touch $SAVE/PAUSE; echo "PAUSE armed at $(date -u +%FT%TZ)"
  while kill -0 $PID 2>/dev/null; do sleep 10; done
  [ -f $SAVE/PAUSED ] || { echo "trainer exited without PAUSED; check $LOG"; exit 1; }
else
  tail -n0 -F "$LOG" | awk -v m="$MIN" '/\[ckpt\] latest\.pt step/ && $4+0 >= m {print; exit}'
  kill -TERM $PID; echo "SIGTERM $PID at $(date -u +%FT%TZ)"
  while kill -0 $PID 2>/dev/null; do sleep 5; done
fi
grep -o '\[ckpt\] latest.pt step [0-9]*' "$LOG" | tail -1
mkdir -p $E/b-913l8-review && cp $SAVE/latest.pt $E/b-913l8-review/pre-$LABEL.pt
nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader
echo "frozen: $E/b-913l8-review/pre-$LABEL.pt"
