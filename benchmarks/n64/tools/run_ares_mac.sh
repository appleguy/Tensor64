#!/bin/bash
# run_ares_mac.sh: Direct headless Ares execution on macOS for N64 benchmarking
# usage: run_ares_mac.sh <rom.z64> <run_name> [timeout_s] [--wait-sram-done]
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
  echo "usage: $0 <rom.z64> <run_name> [timeout_s] [--wait-sram-done]" >&2
  exit 2
fi

ROM=$1
NAME=$2
TIMEOUT=${3:-300}
WAIT_SRAM_DONE=0
if [ "${3:-}" = "--wait-sram-done" ]; then
  TIMEOUT=300
  WAIT_SRAM_DONE=1
fi
if [ "${4:-}" = "--wait-sram-done" ]; then
  WAIT_SRAM_DONE=1
elif [ "$#" -eq 4 ]; then
  echo "unknown option: $4" >&2
  exit 2
fi
RUN_DIR=/tmp/ares_runs/$NAME
mkdir -p "$RUN_DIR"

cp "$ROM" "$RUN_DIR/$NAME.z64"
# Patch bytes 0x3b..0x3d to ASCII "NZL" for 32KB SRAM mapping in Ares
printf 'NZL' | dd of="$RUN_DIR/$NAME.z64" bs=1 seek=59 conv=notrunc 2>/dev/null

rm -f "$RUN_DIR/$NAME.log" "$RUN_DIR/$NAME.ram"
cd "$RUN_DIR"

echo "Starting Ares for $NAME..."
/Applications/ares.app/Contents/MacOS/ares \
  --system "Nintendo 64" \
  --no-file-prompt \
  --setting Audio/Driver=None \
  --setting Video/Driver=Metal \
  --setting Video/Blocking=false \
  --setting Video/ThreadedRenderer=true \
  --setting Input/Defocus=Block \
  --setting Nintendo64/ExpansionPak=true \
  "$NAME.z64" > "$NAME.log" 2>&1 &
APID=$!

START=$(date +%s)
WAIT_NOTICE=0
SAVE_DONE=0
SAVE_INCOMPLETE=0
CRASH_CAPSULE_SAVED=0
TIMED_OUT=0
while true; do
  if [ "$WAIT_SRAM_DONE" -eq 1 ] && [ -f "$NAME.log" ] && \
    grep -q "T64BENCH,SAVE_DMA_COMPLETE,INCOMPLETE_TRUNCATED" "$NAME.log" 2>/dev/null; then
    echo "Telemetry SRAM save finished, but the payload was truncated."
    SAVE_INCOMPLETE=1
    break
  fi
  if [ -f "$NAME.log" ] && grep -q "T64BENCH,CRASH_SELFTEST,capsule_saved=1" "$NAME.log" 2>/dev/null; then
    echo "Crash self-test capsule persisted in guest SRAM."
    SAVE_DONE=1
    CRASH_CAPSULE_SAVED=1
    break
  fi
  if [ -f "$NAME.log" ] && grep -Eq "T64BENCH,(DONE|SMOL_RUN_DONE|SMOL_ERROR|PI_CALIBRATION_DONE,1|SAVE_DMA_COMPLETE,DONE)" "$NAME.log" 2>/dev/null; then
    if [ "$WAIT_SRAM_DONE" -eq 0 ] || grep -q "T64BENCH,SAVE_DMA_COMPLETE,DONE" "$NAME.log" 2>/dev/null; then
      echo "Completed in $(( $(date +%s) - START ))s!"
      SAVE_DONE=1
      break
    fi
    if [ "$WAIT_NOTICE" -eq 0 ]; then
      echo "ROM completion observed; waiting for T64BENCH,SAVE_DMA_COMPLETE,DONE..."
      WAIT_NOTICE=1
    fi
  fi
  if [ $(( $(date +%s) - START )) -ge $TIMEOUT ]; then
    echo "Timeout after ${TIMEOUT}s!"
    TIMED_OUT=1
    break
  fi
  sleep 2
done

if [ "$WAIT_SRAM_DONE" -eq 1 ] && [ "$SAVE_DONE" -eq 1 ]; then
  echo "Guest SRAM DMA is complete; requesting an Ares window close to persist $NAME.ram."
  osascript - "$APID" <<'APPLESCRIPT' >/dev/null 2>&1 &
on run argv
    set targetPid to (item 1 of argv) as integer
    tell application "System Events"
        set ps to every application process whose unix id is targetPid
        if (count of ps) > 0 then
            tell item 1 of ps
                if (count of windows) > 0 then perform action "AXClose" of window 1
            end tell
        end if
    end tell
end run
APPLESCRIPT
  CLOSE_PID=$!
  while [ ! -s "$RUN_DIR/$NAME.ram" ]; do
    if [ $(( $(date +%s) - START )) -ge $TIMEOUT ]; then
      echo "Timed out waiting for Ares to persist $NAME.ram." >&2
      TIMED_OUT=1
      break
    fi
    sleep 1
  done
  kill "$CLOSE_PID" 2>/dev/null || true
  wait "$CLOSE_PID" 2>/dev/null || true
  if [ -s "$RUN_DIR/$NAME.ram" ]; then
    echo "Ares save file written: $RUN_DIR/$NAME.ram ($(wc -c < "$RUN_DIR/$NAME.ram" | tr -d ' ') bytes)."
  fi
fi

if [ "$WAIT_SRAM_DONE" -eq 0 ] || [ "$SAVE_DONE" -ne 1 ] || [ -s "$RUN_DIR/$NAME.ram" ]; then
  kill "$APID" 2>/dev/null || true
  wait "$APID" 2>/dev/null || true
fi

if [ "$CRASH_CAPSULE_SAVED" -eq 1 ]; then
  echo "Ares completion class: crash-capsule self-test"
fi
echo "=== T64BENCH Log Output ==="
grep "T64BENCH" "$NAME.log"

if [ "$WAIT_SRAM_DONE" -eq 1 ] && { [ "$SAVE_DONE" -ne 1 ] || [ ! -s "$RUN_DIR/$NAME.ram" ]; }; then
  if [ "$TIMED_OUT" -eq 1 ]; then
    echo "No complete, persisted SRAM capture was available before timeout." >&2
  elif [ "$SAVE_INCOMPLETE" -eq 1 ]; then
    echo "The SRAM image may be extracted for diagnosis, but it is not a complete capture." >&2
  else
    echo "A completed SRAM marker was not observed." >&2
  fi
  exit 1
fi
