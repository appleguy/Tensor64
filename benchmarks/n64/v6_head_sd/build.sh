#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

build_dir=/Volumes/NVM/T64-build/v6-head-sd-20261228
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST=head_sd_host
    ' head_sd "$rules" "$1"
}

fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
run 'test ! -e v6_head_sd.z64'
python3 -B emit.py header-test | build header-test
python3 -B emit.py host | build host
run 'obj/head_sd_host carrier >obj/carrier.bin'
for target in guest q6 strip embed; do
    input=$target
    [[ "$target" != embed ]] || input=embed.S
    python3 -B emit.py "$input" | build "$target"
done
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_head_sd.z64 </dev/null
run 'cmp obj/q6.bin ../v6-head-signed-stream-20261228/obj/q6.bin &&
     cmp obj/strip.bin ../v6-head-signed-stream-20261228/obj/strip.bin &&
     cmp obj/carrier.bin ../v6-head-signed-stream-20261228/obj/carrier.bin'
run 'python3 -B -c '"'"'
from pathlib import Path
rom = Path("v6_head_sd.z64").read_bytes()
data = Path("obj/carrier.bin").read_bytes()
assert rom[0x81000:0x81000+len(data)] == data
print("linked carrier and both IMEM images match .101")
'"'"''
