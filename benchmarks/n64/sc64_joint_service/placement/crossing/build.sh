#!/usr/bin/env bash
# Run from this source directory with an output-directory command prefix.
set -euo pipefail
runner=("$@")
rules=$(python3 -B emit.py rules)
build() {
    "${runner[@]}" bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' crossing "$rules" "$1"
}
"${runner[@]}" mkdir -p obj
python3 -B emit.py host.c | build host
python3 -B emit.py guest.c | build guest
python3 -B emit.py sdk/sc64aux.c | build sc64aux
python3 -B emit.py sdk/crash_recovery.c | build crash_recovery
python3 -B emit.py sdk/common/t64_status.c | build status
build sc64_pi_crossing.z64 </dev/null
"${runner[@]}" python3 -B - < verify.py
