#!/usr/bin/env bash
# Optional argv runs on the SDK host in the intended output directory.
set -eo pipefail
runner=("$@")
rules=$(python3 stream.py makefile)

compile() {
    python3 stream.py "$1" | "${runner[@]}" bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' vi "$rules" "$2"
}

"${runner[@]}" mkdir -p obj
python3 stream.py period | "${runner[@]}" bash -ec 'cat >obj/q8_pi_pipe_period.bin'
compile guest host
compile guest guest
compile sc64aux.c sc64aux
compile crash_recovery.c crash_recovery
compile common/t64_status.c status
"${runner[@]}" bash -ec '
    export TMPDIR="$PWD/obj"
    make -B -f <(printf "%s\n" "$1") q8_pi_sd_vi.z64
' vi "$rules"
