#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=/Volumes/NVM/T64-build/v6-runtime-lease-20261227
workspace=$(git rev-parse --show-toplevel)/..
layout="$workspace/codesign/l1-20261211/cycle-12b-20261212/specialists/v6-weight-c128-20261227/layout"
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST=lease_host
    ' lease "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
run 'test ! -e v6_runtime_lease.z64'
python3 -B emit.py host | build host
run 'obj/lease_host carrier >obj/carrier.bin'
python3 -B emit.py guest | build guest
build q4 <"$layout/affine/rsp_affine.S"
build q6 <"$layout/tile/rsp_q6_tile.S"
python3 -B emit.py embed | build embed
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_runtime_lease.z64 </dev/null
run 'python3 -B -c '"'"'
from pathlib import Path
rom=Path("v6_runtime_lease.z64").read_bytes()
carrier=Path("obj/carrier.bin").read_bytes()
start=0x81000
assert len(carrier)==131072+65520 and rom[start:start+len(carrier)]==carrier
assert not any(carrier[65520:131072])
assert carrier[:65520]!=carrier[131072:]
print(f"carrier=0x{start:x},0x{start+131072:x} bytes_each=65520 rom_bytes={len(rom)}")
'"'"' && zhash v6_runtime_lease.z64'
