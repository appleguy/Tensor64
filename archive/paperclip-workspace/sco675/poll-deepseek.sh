#!/bin/zsh
# SCO-675 poller: watch DeepSeek 19120 live state, Qwen slot states, and id_slot test responses.
# Runs up to ~40 min, appends timestamped lines to poll.log.
set -u
DIR=/Volumes/NVM/Paperclip/workspaces/tensor64/sco675
LOG=$DIR/poll.log
: > "$LOG"
end=$((SECONDS + 2400))
while [ $SECONDS -lt $end ]; do
  ts=$(date +%H:%M:%S)
  out=$(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes wrx80 'powershell -NoProfile -Command -' < "$DIR/poll.ps1" 2>/dev/null)
  echo "== $ts" >> "$LOG"
  echo "$out" >> "$LOG"
  sleep 20
done
echo "POLLER DONE" >> "$LOG"
