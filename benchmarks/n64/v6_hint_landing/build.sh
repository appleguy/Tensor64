#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=/Volumes/NVM/T64-build/v6-hint-landing-verified-20261228
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST=hint_landing_host
    ' hint_landing "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
run 'test ! -e v6_hint_landing.z64'
python3 -B emit.py host | build host
run 'obj/hint_landing_host carrier > obj/carrier.bin'
python3 -B emit.py rsp | build value_ucode
python3 -B emit.py guest | build guest
python3 -B emit.py embed | build embed
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_hint_landing.z64 </dev/null
run 'zhash v6_hint_landing.z64 obj/v6_hint_landing.elf obj/carrier.bin && wc -c v6_hint_landing.z64'
