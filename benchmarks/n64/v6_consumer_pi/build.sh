#!/usr/bin/env bash
set -euo pipefail
build_dir=/Volumes/NVM/T64-build/v6-consumer-pi-20261227
workspace=$(git rev-parse --show-toplevel)/..
layout="$workspace/codesign/l1-20261211/cycle-12b-20261212/specialists/v6-weight-c128-20261227/layout"
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2" HOST_TEST="$3"
    ' paired "$rules" "$1" "${2:-host_consumer}"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
python3 -B emit.py consumer_host | build host
python3 -B emit.py host.c | build host host_pi
python3 -B emit.py guest | build guest
build q4 <"$layout/affine/rsp_affine.S"
build q6 <"$layout/tile/rsp_q6_tile.S"
python3 -B emit.py embed | build embed
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
python3 -B carrier.py | run 'cat >obj/carrier.bin'
build v6_consumer_pi.z64 </dev/null
run python3 -B - v6_consumer_pi.z64 <carrier.py
