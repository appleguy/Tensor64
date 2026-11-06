#!/bin/bash
set -euo pipefail
if [[ $# != 3 ]]; then
    printf '%s\n' 'usage: run_host_check.sh PINNED_SOURCE RESIDENT ASSET_DIR' >&2
    exit 2
fi
source_root=$1
resident=$2
assets=$3
here=$(cd "$(dirname "$0")" && pwd)
core="$source_root/benchmarks/n64/e2e_decoder_v1"
kernels="$source_root/benchmarks/n64/kernels"
cc -O2 -mcpu=native -std=c11 -fno-fast-math -ffp-contract=off \
    -DX5V6_VOCAB=16384 -DX5V6_G=5 -DX5V6_R=2 -DE_F_CFG=704 -DE_LOOPS_CFG=4 \
    -DX5V6_MOE_E=10 -DX5V6_MOE_EXPERT=640 -DX5V6_A2=1 -DX5V6_MOE_ROUTER_GEMV=1 \
    -I "$kernels" -I "$core" "$here/host_asset_check.c" "$kernels/gemv_i4.c" \
    "$kernels/norm_quant.c" -lm -o "$assets/host_asset_check"
"$assets/host_asset_check" "$resident" "$assets/input_rows.bin" \
    "$assets/head_a_codes.bin" "$assets/head_a_scales.bin" \
    "$assets/head_b_codes.bin" "$assets/head_b_scales.bin"
