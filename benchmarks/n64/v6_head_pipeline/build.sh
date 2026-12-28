#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=/Volumes/NVM/T64-build/v6-head-pipeline-release-20261228
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST=head_pipeline_host
    ' head_pipeline "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
run 'test ! -e v6_head_pipeline.z64'
python3 -B emit.py header-test | build header-test
python3 -B emit.py host | build host
run 'obj/head_pipeline_host carrier >obj/carrier.bin'
python3 -B emit.py guest | build guest
python3 -B emit.py q6 | build q6
python3 -B emit.py strip | build strip
python3 -B emit.py embed.S | build embed
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_head_pipeline.z64 </dev/null
run 'cmp obj/carrier.bin ../v6-signed-pi-20261227/obj/carrier.bin && cmp obj/q6.bin ../v6-signed-pi-20261227/obj/q6.bin'
run 'python3 -B -c '"'"'
from pathlib import Path
r=Path("v6_head_pipeline.z64").read_bytes()
c=Path("obj/carrier.bin").read_bytes()
assert r[0x81000:0x81000+len(c)]==c
assert 0xa1000%131072+65520 <= 131072
print("same carrier at 0x81000, signed head at [0xa1000,0xb0ff0)")
'"'"''
