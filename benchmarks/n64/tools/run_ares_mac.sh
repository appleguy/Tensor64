#!/bin/bash
# run_ares_mac.sh: Direct headless Ares execution on macOS for N64 benchmarking
# usage: run_ares_mac.sh <rom.z64> <run_name> [timeout_s]
set -euo pipefail

ROM=$1
NAME=$2
TIMEOUT=${3:-300}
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
while true; do
  if [ -f "$NAME.log" ] && grep -q "T64BENCH,DONE\|T64BENCH,SMOL_RUN_DONE\|T64BENCH,SMOL_ERROR" "$NAME.log" 2>/dev/null; then
    echo "Completed in $(( $(date +%s) - START ))s!"
    break
  fi
  if [ $(( $(date +%s) - START )) -ge $TIMEOUT ]; then
    echo "Timeout after ${TIMEOUT}s!"
    break
  fi
  sleep 2
done

kill $APID 2>/dev/null || true
wait $APID 2>/dev/null || true

echo "=== T64BENCH Log Output ==="
grep "T64BENCH" "$NAME.log"
