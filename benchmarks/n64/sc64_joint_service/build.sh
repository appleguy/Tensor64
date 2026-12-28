#!/usr/bin/env bash
# Run from this directory. An optional argv prefix runs on the toolchain
# host inside an existing build directory and preserves stdin and argv.
set -euo pipefail
runner=("$@")
rules=$(<Makefile)
compile() {
    python3 -B stream.py "$1" | "${runner[@]}" bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' joint "$rules" "$2"
}

"${runner[@]}" mkdir -p obj
compile joint/host.c host
compile joint/guest.c guest
compile sc64aux.c sc64aux
compile crash_recovery.c crash_recovery
compile common/t64_status.c status
compile joint/guest.c sc64_joint_service.z64
"${runner[@]}" python3 -B - < verify.py
