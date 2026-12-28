#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=/Volumes/NVM/T64-build/v6-activation-carry-20261228
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST=activation_carry_host
    ' activation_carry "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
run 'test ! -e v6_activation_carry.z64'
python3 -B emit.py header-test | build header-test
python3 -B emit.py host | build host
run 'obj/activation_carry_host carrier >obj/carrier.bin'
python3 -B emit.py guest | build guest
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_activation_carry.z64 </dev/null
run python3 -B - <<'PY'
from pathlib import Path
rom = Path("v6_activation_carry.z64").read_bytes()
carrier = Path("obj/carrier.bin").read_bytes()
assert rom[0x81000:0x81000+len(carrier)] == carrier
for name, start, size in (("v6-signed-pi",0x81000,26880),("v6-bank-pi",0xc1000,18944)):
    old = Path(f"../{name}-20261227/obj/carrier.bin").read_bytes()
    off = start-0x81000
    assert len(old) >= off+size and rom[start:start+size] == old[off:off+size], name
    print(f"{name} identical carrier packet at {start:#x} + {size}")
PY
