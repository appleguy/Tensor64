#!/usr/bin/env bash
set -euo pipefail
runner=("$@")
rules=$(<Makefile)
build() {
    "${runner[@]}" bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' submit "$rules" "$1"
}
"${runner[@]}" mkdir -p obj
python3 -B emit.py host.c | build host
python3 -B emit.py guest.c | build guest
python3 -B emit.py overlay | build overlay
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build sol5_submit_v1.z64 </dev/null
"${runner[@]}" python3 -B - < verify.py
