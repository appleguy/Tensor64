#!/bin/bash
# Sequential emulator-only functional check; never opens a physical console.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo 'usage: run_ares_check.sh G5L2_BUILD RUN_ROOT NEW_RUN_NAME' >&2; exit 2
fi
build=$(cd "$1" && pwd)
mkdir -p "$2"
root=$(cd "$2" && pwd)
name=$3
if [[ "$name" == */* || -z "$name" || "$name" == . || "$name" == .. ]]; then
    echo 'run name must be one new path component' >&2; exit 2
fi
run="$root/$name"
if [[ -e "$run" ]]; then echo "run already exists: $run" >&2; exit 2; fi
mkdir -p "$run"
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
# The generic runner's telemetry extractor rejects the heldout_x5_v6 schema.
# Its exit code is therefore not a verdict; require the actual CRC-checked DONE
# envelope, matching build ID, four oracle logits CRCs, and allocation record.
set +e
T64_ARES_RUN_ROOT="$root" ARES_PERSIST_TIMEOUT=20 \
    bash "$repo/benchmarks/n64/tools/run_ares_mac.sh" "$build/x5v6_g5l2.z64" "$name" "${T64_G3_ARES_TIMEOUT:-100}" --wait-sram-done \
    > "$run/runner.log" 2>&1
rc=$?
set -e
if [[ ! -f "$run/$name.ram" ]]; then echo "Ares runner $rc: no SRAM image" >&2; exit 1; fi
python3 "$repo/scripts/check_g3_stream_ares_v1.py" --build "$build" --sram "$run/$name.ram"
echo "Ares runner exit=$rc; G3 SRAM/oracle check passed (emulator only)."
