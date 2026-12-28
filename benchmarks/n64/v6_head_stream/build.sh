#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=/Volumes/NVM/T64-build/v6-head-stream-20261227
workspace=$(git rev-parse --show-toplevel)/..
layout="$workspace/codesign/l1-20261211/cycle-12b-20261212/specialists/v6-weight-c128-20261227/layout"
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST=head_stream_host
    ' head_stream "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
python3 -B emit.py host | build host
run 'obj/head_stream_host carrier >obj/carrier.bin'
python3 -B emit.py guest | build guest
build q4 <"$layout/affine/rsp_affine.S"
build q6 <"$layout/tile/rsp_q6_tile.S"
python3 -B emit.py embed | build embed
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_head_stream.z64 </dev/null
run 'python3 -B -c '"'"'
from pathlib import Path
rom = Path("v6_head_stream.z64").read_bytes()
carrier = Path("obj/carrier.bin").read_bytes()
start, stop = 0x81000, 0x2a0000+65520+45360
assert stop-start == len(carrier) and rom[start:stop] == carrier
assert not any(carrier[:0xa0000-start])
print(f"carrier=0x{start:x}..0x{stop:x} rom_bytes={len(rom)}")
'"'"' && zhash v6_head_stream.z64'
