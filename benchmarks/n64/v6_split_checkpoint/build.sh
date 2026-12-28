#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=/Volumes/NVM/T64-build/v6-split-checkpoint-20261228
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST=split_checkpoint_host
    ' split_checkpoint "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
run 'test ! -e v6_split_checkpoint.z64'
python3 -B emit.py header-test | build header-test
python3 -B emit.py host | build host
run 'obj/split_checkpoint_host carrier >obj/carrier.bin'
python3 -B emit.py guest | build guest
python3 -B emit.py q6 | build q6
python3 -B emit.py embed.S | build embed
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_split_checkpoint.z64 </dev/null
run 'cmp obj/q6.bin ../v6-head-signed-stream-20261228/obj/q6.bin'
run 'python3 -B -c '"'"'
from pathlib import Path
rom = Path("v6_split_checkpoint.z64").read_bytes()
data = Path("obj/carrier.bin").read_bytes()
asset, seam, low, high = 0x81000, 0xa0000, 12544, 14336
assert len(data) == seam+high-asset and rom[asset:seam+high] == data
assert not any(rom[asset:seam-low])
assert any(rom[seam-low:seam]) and any(rom[seam:seam+high])
print(f"carrier low=0x{seam-low:x}..0x{seam:x} high=0x{seam:x}..0x{seam+high:x}")
'"'"''
