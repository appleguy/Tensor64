#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=/Volumes/NVM/T64-build/v6-qkv-train-20261228
workspace=$(git rev-parse --show-toplevel)/..
layout="$workspace/codesign/l1-20261211/cycle-12b-20261212/specialists/v6-weight-c128-20261227/layout"
rules=$(python3 -B emit.py rules)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -f <(printf "%s\n" "$1") "$2" HOST_TEST=qkv_train_host
    ' qkv_train "$rules" "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
run 'test ! -e v6_qkv_train.z64 || test -w v6_qkv_train.z64'
run 'python3 -B -' <ld.py
python3 -B emit.py host | build host
run 'obj/qkv_train_host carrier >obj/carrier.bin'
python3 -B emit.py guest | build guest
build q4 <"$layout/affine/rsp_affine.S"
run 'cmp obj/q4.bin /Volumes/NVM/T64-build/v6-k3-color-20261228/obj/q4.bin'
python3 -B emit.py embed | build embed
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build v6_qkv_train.z64 </dev/null
