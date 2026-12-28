#!/usr/bin/env bash
# Run from this folder with a toolchain host prefix, like the original probe.
set -euo pipefail
runner=("$@")
rules=$(python3 -B emit.py rules)
build() {
    "${runner[@]}" bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' scanout "$rules" "$1"
}
"${runner[@]}" mkdir -p obj
python3 -B emit.py host.c | build host
python3 -B emit.py guest.c | build guest
python3 -B ../stream.py sdk/sc64aux.c | build sc64aux
python3 -B ../stream.py sdk/crash_recovery.c | build crash_recovery
python3 -B ../stream.py sdk/common/t64_status.c | build status
build sc64_pi_scanout.z64 </dev/null
python3 -B emit.py verify | "${runner[@]}" python3 -B -
