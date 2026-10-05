#!/bin/bash
# Validate Tensor64's two-boot crash recovery gate under Ares.
# This proves SRAM persistence + recovery control flow only. It is not evidence
# for physical N64 RESET/cold-boot state or SC64 AUX behavior.
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
  echo "usage: $0 <crash-selftest-rom.z64> [name] [timeout_s]" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BENCH_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
ROOT=$(cd "$BENCH_DIR/../.." && pwd)
GUARD="$ROOT/scripts/check_upstream_main_only.sh"
RUN_ARES="$SCRIPT_DIR/run_ares_mac.sh"
ARES=/Applications/ares.app/Contents/MacOS/ares

ROM=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
NAME=${2:-crash-recovery-two-boot}
TIMEOUT=${3:-45}

cd "$ROOT"
zsh "$GUARD"

if [ ! -f "$ROM" ]; then
  echo "ROM not found: $ROM" >&2
  exit 2
fi
if [ ! -x "$ARES" ]; then
  echo "Ares not found: $ARES" >&2
  exit 2
fi

PHASE1="${NAME}-phase1"
DIR1="/tmp/ares_runs/$PHASE1"

rm -rf "$DIR1"

echo "=== phase 1: create a real CPU exception capsule ==="
zsh "$GUARD"
"$RUN_ARES" "$ROM" "$PHASE1" "$TIMEOUT" --wait-sram-done

RAM1="$DIR1/$PHASE1.ram"
LOG1="$DIR1/$PHASE1.log"
if [ ! -s "$RAM1" ]; then
  echo "phase 1 did not persist SRAM: $RAM1" >&2
  exit 1
fi
if ! grep -q 'T64BENCH,CRASH_SELFTEST,capsule_saved=1' "$LOG1"; then
  echo "phase 1 lacks crash-capsule persistence marker" >&2
  exit 1
fi

echo "=== phase 2: reboot the same ROM with preserved crash SRAM ==="
# Ares keys save loading to the original cartridge path/name. Reuse the exact
# phase-1 ROM and run directory; only move the first log aside.
mv "$LOG1" "$DIR1/$PHASE1.phase1.log"
LOG2="$DIR1/$PHASE1.phase2.log"
rm -f "$LOG2"

cd "$DIR1"
"$ARES" \
  --system "Nintendo 64" \
  --no-file-prompt \
  --setting Audio/Driver=None \
  --setting Video/Driver=Metal \
  --setting Video/Blocking=false \
  --setting Video/ThreadedRenderer=true \
  --setting Input/Defocus=Block \
  --setting Nintendo64/ExpansionPak=true \
  "$PHASE1.z64" > "$LOG2" 2>&1 &
APID=$!

cleanup() {
  kill "$APID" 2>/dev/null || true
  wait "$APID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

START=$(date +%s)
SAW_PASS=0
while [ $(( $(date +%s) - START )) -lt "$TIMEOUT" ]; do
  # Startup recovery runs before debug_init_emulog(); this marker is emitted
  # only after the preserved crash capsule passed the bounded recovery gate.
  if grep -q 'T64LIVE,CRASH_SELFTEST_GATE_PASS,kind=3,held=1' "$LOG2" 2>/dev/null; then
    SAW_PASS=1
    break
  fi
  if grep -q 'T64LIVE,CRASH_SELFTEST_GATE_FAIL' "$LOG2" 2>/dev/null; then
    break
  fi
  if ! kill -0 "$APID" 2>/dev/null; then
    break
  fi
  sleep 1
done

if [ "$SAW_PASS" -ne 1 ]; then
  echo "phase 2 did not pass the recovery gate for the preserved T64CRSH2 capsule" >&2
  tail -n 120 "$LOG2" >&2 || true
  exit 1
fi

echo "PASS: phase 2 detected crash SRAM and completed the 10-second recovery gate."
grep -E 'T64LIVE,CRASH_SELFTEST_GATE_PASS,kind=3,held=1' "$LOG2"
