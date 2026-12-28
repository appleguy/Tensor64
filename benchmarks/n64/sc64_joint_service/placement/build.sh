#!/usr/bin/env bash
# Optional argv prefix runs in the existing output directory on the toolchain host.
set -euo pipefail
runner=("$@")
rules=$(<Makefile)
build() {
    "${runner[@]}" bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' location "$rules" "$1"
}
compile() {
    python3 -B stream.py "$1" | build "$2"
}
"${runner[@]}" mkdir -p obj
compile host.c host
compile guest.c guest
compile sdk/sc64aux.c sc64aux
compile sdk/crash_recovery.c crash_recovery
compile sdk/common/t64_status.c status
build sc64_pi_placement.z64 </dev/null
"${runner[@]}" python3 -B - < verify.py
