#!/usr/bin/env bash
set -euo pipefail
build_dir=/Volumes/NVM/T64-build/v6-consumer-v1-20261227
workspace=$(git rev-parse --show-toplevel)/..
layout="$workspace/codesign/l1-20261211/cycle-12b-20261212/specialists/v6-weight-c128-20261227/layout"
upstream=../sol5_submit_v1
support=07bc20427dc8d912c5aa028cce0e75ffdb9778cd
git show "$support:benchmarks/n64/sol5_submit_v1/emit.py" | cmp - "$upstream/emit.py"
rules=$(<Makefile)
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
build() {
    run bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' consumer "$rules" "$1"
}
emit_support() { (cd "$upstream" && python3 -B emit.py "$1"); }
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$build_dir/obj"
build host <consumer.c
{
    for header in crash_recovery.h common/t64_status.h sc64aux.h; do
        emit_support "sdk/$header"
    done
    sed '/^#include "sdk\//d' consumer.c
} | build guest
build q4 <"$layout/affine/rsp_affine.S"
build q6 <"$layout/tile/rsp_q6_tile.S"
build embed <embed.S
emit_support sdk/sc64aux.c | build sc64aux
emit_support sdk/crash_recovery.c | build crash_recovery
emit_support sdk/common/t64_status.c | build status
build v6_consumer_v1.z64 </dev/null
