#!/bin/bash
# trace.sh EMU_BUILD OUT [TOKEN]: record every cache access of one token of each prompt in the emulator (ares with T64_CACHE_TRACE).
# EMU_BUILD holds demo-emu.z64 and src/ (its objects), built with -DN1_CT so demo.c marks where each token starts.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); W=$(cd "$1" && pwd); O=$2; TOK=${3:-20}
test ! -e "$O"; mkdir -p "$O"; cp -cRp "$W/src/." "$O/"; cp -c "$W/demo-emu.z64" "$O/"   # APFS clones; O=$(cd "$O" && pwd)
T64_CACHE_TRACE=$O/trace.bin T64_CACHE_TRACE_TOKEN=$TOK T64_CACHE_TRACE_SNAP=$O/snap.txt LIMIT=2400 nice -n 5 python3 "$H/emu_run.py" "$O/demo-emu.z64" "$O" > "$O/emu.log"
[ -s "$O/trace.bin" ] || { echo "STOP: empty trace (was the ROM built with -DN1_CT?)"; exit 3; }
