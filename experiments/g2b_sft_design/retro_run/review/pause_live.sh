#!/bin/bash
# WRX80: freeze a copy of the live retro run's first resumable latest.pt at step >= MIN for review_checkpoint.sh.
# usage (from the Mac): ssh wrx80 bash -s MIN LABEL [copy|pause] [d640|d512] < pause_live.sh   e.g. 7632 1B (first ckpt_step past 1B)
# copy (default, pod cooldown): the run keeps training; the copy is taken right after the save (rotation is a rename).
# pause (GPU2 fallback): the run is stopped there; relaunch it with resume_live.sh once the cooldown is done.
# A run launched with --pause-file (resume_live.sh) pauses gracefully via PAUSE; the original launch has none, so it is
# stopped with SIGTERM right after the "[ckpt] latest.pt step N" line (saves every 20 min; at most one step is redone).
set -euo pipefail
MIN=$1 LABEL=$2 MODE=${3:-copy} RUN=${4:-d640}
E=/srv/wrx-windows/E/Tensor64; T=/srv/wrx-windows/T/Tensor64/b-913l8-retro
if [ "$RUN" = d640 ]; then SAVE=/srv/wNVM/AI_Agent_Runtime/t64-d640-run LOG=$T/run_d640.log PAT="train_t64cs_d640.py --data-dir $T/mix8k --save-dir $SAVE"
else SAVE=$E/b-913l8-retro-run LOG=$T/run_retro.log PAT="train_t64cs_retro.py --data-dir $T/mix --save-dir $SAVE"; fi
PID=$(pgrep -f "$PAT" | head -1) || { echo "live run not running"; exit 1; }
if [ "$MODE" = copy ]; then
  tail -n0 -F "$LOG" | awk -v m="$MIN" '/\[ckpt\] latest\.pt step/ && $4+0 >= m {print; exit}' || true  # tail ends on SIGPIPE
elif tr '\0' ' ' < /proc/$PID/cmdline | grep -q -- '--pause-file'; then
  until [ "$(tail -1 $SAVE/progress.jsonl | python3 -c 'import json,sys; print(json.load(sys.stdin)["step"])')" -ge "$MIN" ]; do sleep 60; done
  touch $SAVE/PAUSE; echo "PAUSE armed at $(date -u +%FT%TZ)"
  while kill -0 $PID 2>/dev/null; do sleep 10; done
  [ -f $SAVE/PAUSED ] || { echo "trainer exited without PAUSED; check $LOG"; exit 1; }
else
  tail -n0 -F "$LOG" | awk -v m="$MIN" '/\[ckpt\] latest\.pt step/ && $4+0 >= m {print; exit}' || true  # tail ends on SIGPIPE
  kill -TERM $PID; echo "SIGTERM $PID at $(date -u +%FT%TZ)"
  while kill -0 $PID 2>/dev/null; do sleep 5; done
fi
grep -o '\[ckpt\] latest.pt step [0-9]*' "$LOG" | tail -1
F=/srv/wNVM/AI_Agent_Runtime/t64-review-frozen  # not E: (full); wNVM is RAID0: the Mac pulls this copy for the pod
mkdir -p $F && cp $SAVE/latest.pt $F/pre-$LABEL-$RUN.pt
[ "$MODE" = copy ] || nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader
echo "frozen: $F/pre-$LABEL-$RUN.pt"
