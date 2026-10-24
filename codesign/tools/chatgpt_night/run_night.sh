#!/bin/bash
# Pace the overnight ChatGPT Web dispatches (see README.md). Leave running; safe to restart (skips slots already started).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
P=/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/chatgpt_night_20261024
RUN=/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/chatgpt-night-20261024
DRV=/Volumes/NVM/AI_Coding_Projects/zagent/ops/fleet/zd_thread_driver.py
DAY=2026-10-24
mkdir -p "$RUN/logs"
log() { echo "$(date +%FT%T%z) $*" >> "$RUN/runner.log"; }
log "runner start pid $$"
while read -r slot t slug cls; do
  [ -d "$RUN/q$slot" ] && { log "skip slot $slot (already started)"; continue; }
  target=$(date -j -f '%Y-%m-%d %H:%M' "$DAY $t" +%s); now=$(date +%s)
  [ "$target" -gt "$now" ] && sleep $((target - now))
  max=3; [ "$cls" = repo-work ] && max=4
  mkdir -p "$RUN/q$slot"; cp "$P/night${slot}_${slug}.md" "$RUN/q$slot/"
  log "dispatch slot $slot $slug ($cls, max $max turns)"
  ( python3 "$DRV" "$RUN/q$slot" --workers 1 --max-turns $max --busy-retries 40 >> "$RUN/logs/driver-$slot.log" 2>&1
    log "finished slot $slot rc=$?"; bash "$HERE/digest.sh" ) &
done < <(jq -r '.[] | "\(.slot) \(.time) \(.slug) \(.cls)"' "$P/MANIFEST.json")
wait
log "all slots finished"
bash "$HERE/digest.sh"
