#!/usr/bin/env bash
# Run from here with N64_INST set, or pass a command prefix that accepts
# literal argv and stdin in the build directory. Set N64_INST on that host.
# All SDK inputs except the SDK itself come from this fixture or BASE.
# The host exercises the schedule. Ares only exercises fallback arithmetic.
set -eo pipefail
runner=("$@")
rules=$(<Makefile)
rom=q8_sd_chain_prefix.z64

# Give the SDK its normal .S paths through pipes. No guest source is staged.
build() {
    python3 stream.py "$1" | "${runner[@]}" bash -ec '
        mkdir -p obj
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
        make -f <(printf "%s\n" "$1") "$2" "${@:3}"
    ' build "$rules" "$2" "${@:3}"
}

"${runner[@]}" mkdir -p obj
python3 stream.py q8_pi_capture/payload.py | "${runner[@]}" python3 - generate obj/payload.bin
build q8_sd_overlap/q8_sd_overlap.c host
build q8_sd_overlap/q8_sd_overlap.c guest
build crash_recovery.c crash_recovery
build sc64aux.c sc64aux
build common/t64_status.c t64_status_romfs
build q8_sd_overlap/rsp_wfmt_q8_pre.S obj/rsp_wfmt_q8_pre.o
build q8_sd_overlap/rsp_q8_resident.S obj/rsp_q8_resident.o
build q8_sd_overlap/q8_sd_rsp_cache.ld "$rom"
python3 stream.py q8_pi_capture/payload.py | "${runner[@]}" python3 - verify "$rom"
build q8_sd_overlap/verify_q8_rsp_cache.py check
