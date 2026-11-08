#!/bin/bash
set -euo pipefail
if [[ $# != 1 ]]; then echo 'usage: run_step_check.sh PINNED_SOURCE' >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d /Volumes/NVM/AI_Agent_Runtime/tmp/g3-step.XXXXXXXX)
cp -R "$1/benchmarks" "$work/"
python3 "$here/stage_decoder.py" "$work"
core="$work/benchmarks/n64/e2e_decoder_v1"
for ctx in 128 256; do
    cc -O2 -mcpu=native -std=c11 -fno-fast-math -ffp-contract=off \
        -DX5V6_CTX="$ctx" -DX5V6_VOCAB=16384 -DX5V6_G=5 -DX5V6_R=2 \
        -DE_F_CFG=704 -DE_LOOPS_CFG=4 -DX5V6_MOE_E=10 -DX5V6_MOE_EXPERT=640 \
        -DX5V6_A2=1 -DX5V6_MOE_ROUTER_GEMV=1 -I "$core" \
        -I "$work/benchmarks/n64/kernels" "$here/test_step.c" "$core/e2e_core.c" \
        -lm -o "$work/test_step_$ctx"
    "$work/test_step_$ctx"
done
if python3 "$here/stage_decoder.py" "$work" >"$work/restage.log" 2>&1; then
    echo 'ERROR: staging twice should fail closed' >&2; exit 1
fi
echo 'source drift/re-staging rejection: PASS'
cc -O2 -mcpu=native -std=c11 -I "$here" "$here/test_row_chunks.c" -o "$work/test_row_chunks"
"$work/test_row_chunks"
cp "$here/input_row.h" "$work/g3_input_row.h"
for ways in 0 1 16; do
    enabled=1; [[ $ways == 0 ]] && enabled=0
    cc -O2 -mcpu=native -std=c11 -DG3_INPUT_ROW_CACHE="$enabled" -DG3_INPUT_CACHE_WAYS="$ways" \
        -I "$work" -I "$here" "$here/test_guest_reader.c" -o "$work/test_guest_reader"
    "$work/test_guest_reader"
done
