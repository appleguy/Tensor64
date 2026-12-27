#!/usr/bin/env bash
# Optionally pass a command prefix that runs on the toolchain host
# in the intended output directory and preserves stdin and argv.
set -eo pipefail
runner=("$@")
rules=$(<Makefile)

compile() {
    python3 stream.py "$1" | "${runner[@]}" bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' window "$rules" "$2"
}

"${runner[@]}" mkdir -p obj
python3 stream.py period | "${runner[@]}" bash -ec 'cat >obj/q8_pi_pipe_period.bin'
compile guest host
compile guest guest
compile sc64aux.c sc64aux
compile crash_recovery.c crash_recovery
compile common/t64_status.c status
compile guest q8_pi_sd_window.z64
