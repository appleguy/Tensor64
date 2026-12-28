#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=/Volumes/NVM/T64-build/v6-head-signed-stream-20261228
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST=head_signed_stream_host
    ' head_signed_stream "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
run 'test ! -e v6_head_signed_stream.z64'
python3 -B emit.py header-test | build header-test
python3 -B emit.py host | build host
run 'obj/head_signed_stream_host carrier >obj/carrier.bin'
python3 -B emit.py guest | build guest
python3 -B emit.py q6 | build q6
python3 -B emit.py strip | build strip
python3 -B emit.py embed.S | build embed
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_head_signed_stream.z64 </dev/null
run 'cmp obj/q6.bin ../v6-head-pipeline-release-20261228/obj/q6.bin && cmp obj/strip.bin ../v6-head-pipeline-release-20261228/obj/strip.bin'
run 'python3 -B -c '"'"'
from pathlib import Path
rom = Path("v6_head_signed_stream.z64").read_bytes()
data = Path("obj/carrier.bin").read_bytes()
assert len(data) == 0x2afff0 + 72*630 - 0x81000
assert rom[0x81000:0x81000+len(data)] == data
for page in range(8):
    off = 0x1a0000+page*0x20000
    assert not any(rom[off+131040:off+131072])
assert len({rom[0x1a0000+(b//2)*0x20000+(b%2)*65520:
                0x1a0000+(b//2)*0x20000+(b%2)*65520+65520] for b in range(16)}) == 16
print("carrier at 0x81000; 16 distinct full-band payloads, 8 page seams and 1 tail")
'"'"''
