#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=/Volumes/NVM/T64-build/v6-logical-order-20261228
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST=logical_order_host
    ' logical_order "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
run 'test ! -e v6_logical_order.z64'
python3 -B emit.py header-test | build header-test
python3 -B emit.py host | build host
run 'obj/logical_order_host carrier >obj/carrier.bin'
for target in guest q6 embed; do
    input=$target
    [[ "$target" != embed ]] || input=embed.S
    python3 -B emit.py "$input" | build "$target"
done
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_logical_order.z64 </dev/null
run 'cmp obj/q6.bin ../v6-split-checkpoint-20261228/obj/q6.bin'
run 'python3 -B -c '"'"'
from pathlib import Path
rom = Path("v6_logical_order.z64").read_bytes()
data = Path("obj/carrier.bin").read_bytes()
asset, first, stride, n = 0x81000, 0xa0000, 0x20000, 26880
assert len(data) == first+3*stride+n-asset and rom[asset:asset+len(data)] == data
assert len({rom[a:a+n] for a in range(first,first+4*stride,stride)}) == 4
print("4 independent aligned ROM packets, each exactly 26880 B")
'"'"''
