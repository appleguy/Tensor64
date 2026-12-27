#!/usr/bin/env bash
# Optional argv runs on the existing SDK host in the output directory.
set -eo pipefail
runner=("$@")
rules=$(python3 stream.py makefile)
guest=q8_sd_overlap

build() {
    python3 stream.py "$1" | "${runner[@]}" bash -ec '
        export TMPDIR="$PWD/obj"
        case "$2" in
            obj/rsp_*.o)
                fifo=${2%.o}.S
                mkfifo "$fifo"
                trap "rm -f $fifo" EXIT
                exec 3<&0
                cat <&3 >"$fifo" &
                ;;
        esac
        make -B -f <(printf "%s\n" "$1") "$2"
    ' build "$rules" "$2"
}

"${runner[@]}" mkdir -p obj
python3 stream.py q8_pi_capture/payload.py | "${runner[@]}" python3 - generate obj/payload.bin
python3 stream.py early-period | "${runner[@]}" bash -ec 'cat >obj/early-period.bin'
build "$guest/q8_sd_overlap.c" host
build "$guest/q8_sd_overlap.c" guest
build crash_recovery.c crash_recovery
build sc64aux.c sc64aux
build common/t64_status.c t64_status_romfs
build "$guest/rsp_wfmt_q8_pre.S" obj/rsp_wfmt_q8_pre.o
build "$guest/rsp_q8_resident.S" obj/rsp_q8_resident.o
build "$guest/q8_sd_rsp_cache.ld" q8_sd_handoff.z64
build "$guest/verify_q8_rsp_cache.py" check
