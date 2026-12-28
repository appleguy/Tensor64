#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=/Volumes/NVM/T64-build/v6-value-rsp-20261228
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST=value_rsp_host
    ' value_rsp "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
run 'test ! -e v6_value_rsp.z64'
python3 -B emit.py host | build host
run 'obj/value_rsp_host carrier >obj/carrier.bin'
build value_ucode <rsp.S
python3 -B emit.py guest | build guest
python3 -B emit.py embed | build embed
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_value_rsp.z64 </dev/null
run 'python3 -B -c '"'"'
from pathlib import Path
rom=Path("v6_value_rsp.z64").read_bytes()
carrier=Path("obj/carrier.bin").read_bytes()
start=0x81000
assert len(carrier)==52224 and start%131072+52224<=131072
assert rom[start:start+len(carrier)]==carrier
print(f"carrier=0x{start:x}..0x{start+len(carrier):x} rom_bytes={len(rom)}")
'"'"' && zhash v6_value_rsp.z64'
