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
PERSIST_TIMEOUT=${ARES_PERSIST_TIMEOUT:-60}
WAIT_SRAM_DONE=0
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
GUARD="$ROOT/scripts/check_upstream_main_only.sh"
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
RUN_ROOT=${T64_ARES_RUN_ROOT:-/tmp/ares_runs}
RUN_DIR=$RUN_ROOT/$NAME
mkdir -p "$RUN_DIR"

(cd "$ROOT" && zsh "$GUARD")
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
RAM_VALIDATED=0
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
  # A deliberate fail-closed WCheck cell writes its failure record and a
  # SAVE_DMA_COMPLETE,RUN marker, then leaves the guest in its error state.
  # Treat that persisted diagnostic as terminal for the emulator-only run.
  if [ "$WAIT_SRAM_DONE" -eq 0 ] && [ -f "$NAME.log" ] && \
    grep -q "STATUS,heldout_x5_v6,failed" "$NAME.log" 2>/dev/null && \
    grep -q "T64BENCH,SAVE_DMA_COMPLETE,RUN" "$NAME.log" 2>/dev/null; then
    echo "Completed with the expected fail-closed ROM status."
    SAVE_DONE=1
    break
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
  RAM_LAST_HASH=""
  RAM_CHECKED=0
  if [ -s "$RUN_DIR/$NAME.ram" ]; then
    RAM_LAST_HASH=$(shasum -a 256 "$RUN_DIR/$NAME.ram" | awk '{print $1}')
  fi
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
  # A .ram file may already exist from an earlier guest save. Wait for the
  # window-close action, then require the persisted image itself to validate.
  CLOSE_START=$(date +%s)
  while kill -0 "$CLOSE_PID" 2>/dev/null; do
    if [ $(( $(date +%s) - CLOSE_START )) -ge 15 ]; then
      echo "Timed out waiting for the Ares window-close action." >&2
      kill "$CLOSE_PID" 2>/dev/null || true
      break
    fi
    sleep 1
  done
  wait "$CLOSE_PID" 2>/dev/null || true
  PERSIST_START=$(date +%s)
  while true; do
    if [ -s "$RUN_DIR/$NAME.ram" ]; then
      CURRENT_HASH=$(shasum -a 256 "$RUN_DIR/$NAME.ram" | awk '{print $1}')
      if [ "$CURRENT_HASH" != "$RAM_LAST_HASH" ] || [ "$RAM_CHECKED" -eq 0 ]; then
        (cd "$ROOT" && zsh "$GUARD")
        RAM_CHECKED=1
        VALIDATION_OK=0
        if python3 "$ROOT/benchmarks/n64/extract_hardware_telemetry.py" \
            "$RUN_DIR/$NAME.ram" --allow-partial \
            -o "$RUN_DIR/$NAME.telemetry.txt" \
            >"$RUN_DIR/$NAME.validation.txt" 2>&1; then
          if [ "$CRASH_CAPSULE_SAVED" -eq 1 ]; then
            grep -q '^crash capsule: version=2' "$RUN_DIR/$NAME.validation.txt" && \
              VALIDATION_OK=1
          else
            grep -q '^validated T64HW02 complete:' "$RUN_DIR/$NAME.validation.txt" && \
              VALIDATION_OK=1
          fi
        fi
        if [ "$VALIDATION_OK" -eq 1 ]; then
          RAM_VALIDATED=1
          break
        fi
        RAM_LAST_HASH=$CURRENT_HASH
      fi
    fi
    if ! kill -0 "$APID" 2>/dev/null; then
      break
    fi
    if [ $(( $(date +%s) - PERSIST_START )) -ge $PERSIST_TIMEOUT ]; then
      echo "Timed out after ${PERSIST_TIMEOUT}s waiting for Ares to persist $NAME.ram." >&2
      TIMED_OUT=1
      break
    fi
    sleep 1
  done
  if [ "$RAM_VALIDATED" -eq 1 ]; then
    echo "Ares save file written: $RUN_DIR/$NAME.ram ($(wc -c < "$RUN_DIR/$NAME.ram" | tr -d ' ') bytes)."
    if [ "$CRASH_CAPSULE_SAVED" -eq 1 ]; then
      echo "Ares SRAM capture validated with a T64CRSH2 capsule."
    else
      echo "Ares SRAM capture validated with T64HW02 DONE marker."
    fi
  elif [ -s "$RUN_DIR/$NAME.ram" ]; then
    echo "Ares save file written, but it did not validate as a complete T64HW02 capture." >&2
  fi
fi

if kill -0 "$APID" 2>/dev/null; then
  kill "$APID" 2>/dev/null || true
  wait "$APID" 2>/dev/null || true
fi

if [ "$CRASH_CAPSULE_SAVED" -eq 1 ]; then
  echo "Ares completion class: crash-capsule self-test"
fi
echo "=== T64BENCH Log Output ==="
grep "T64BENCH" "$NAME.log"

if [ "$WAIT_SRAM_DONE" -eq 1 ] && { [ "$SAVE_DONE" -ne 1 ] || [ "$RAM_VALIDATED" -ne 1 ]; }; then
  if [ "$TIMED_OUT" -eq 1 ]; then
    echo "No complete, persisted SRAM capture was available before timeout." >&2
  elif [ "$SAVE_INCOMPLETE" -eq 1 ]; then
    echo "The SRAM image may be extracted for diagnosis, but it is not a complete capture." >&2
  else
    echo "The saved Ares SRAM file did not contain a validated T64HW02 DONE marker." >&2
  fi
  exit 1
fi
