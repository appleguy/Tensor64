#!/usr/bin/env bash
# Run here with N64_INST set. Optional argv is a command prefix running
# in an output directory on a toolchain host with stdin and argv preserved.
set -eo pipefail
runner=("$@")
guest=rsp_weight_format_bench
rom=q8_pi_sd_banks.z64
rules=$(<Makefile)

compile() {
    python3 stream.py "$1" | "${runner[@]}" bash -ec '
        export TMPDIR="$PWD/obj"
        # n64.mk selects its RSP recipe by .S basename. Supply that name
        # as a pipe, leaving all input text in the source Git objects.
        if [[ "$2" == obj/rsp_*.o ]]; then
            fifo=${2%.o}.S
            mkfifo "$fifo"
            trap "rm -f $fifo" EXIT
            exec 3<&0
            cat <&3 >"$fifo" &
        fi
        make -B -f <(printf "%s\n" "$1") "$2"
    ' banks "$rules" "$2"
}

period() {
    python3 stream.py period | "${runner[@]}" python3 - --period obj/q8_pi_pipe_period.bin "$@"
}

"${runner[@]}" mkdir -p obj
period
compile "$guest/q8_block_test.c" host
compile "$guest/q8_block_test.c" guest
compile sc64aux.c sc64aux
compile crash_recovery.c crash_recovery
compile common/t64_status.c status
compile "$guest/rsp_wfmt_q8_block.S" obj/rsp_wfmt_q8_block.o
compile "$guest/rsp_wfmt_q8_pre.S" obj/rsp_wfmt_q8_pre.o
compile "$guest/q8_pi_tile_clear.ld" "$rom"
period --verify-rom "$rom"
