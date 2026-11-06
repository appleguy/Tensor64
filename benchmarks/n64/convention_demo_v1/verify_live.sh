#!/bin/bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd -- "$src/../../.." && pwd -P)
out=${1:?usage: verify_live.sh OUTPUT_DIR}
probe=$(rg ' demo_probe$' "$out/live-symbols.txt" | cut -d' ' -f1)
commits=$(rg ' demo_commits$' "$out/live-symbols.txt" | cut -d' ' -f1)
count=$(rg ' demo_commits_n$' "$out/live-symbols.txt" | cut -d' ' -f1)
test -n "$probe" && test -n "$commits" && test -n "$count"
clang -O2 -mcpu=apple-m2 -std=c11 -fno-fast-math -ffp-contract=off -DE_CTX_CFG=256 \
    -I"$repo/benchmarks/n64/e2e_decoder_v1" "$repo/benchmarks/n64/e2e_decoder_v1/host_test.c" \
    "$repo/benchmarks/n64/e2e_decoder_v1/e2e_core.c" -lm -o "$out/host_reference"
for menu in 1 9 24; do
    mkdir -p "$out/live-bm$menu"
    "$out/ares_shell" "$out/live/convention_demo.z64" "0x$probe" "$out/live-bm$menu" \
        "$src/controller_bm$menu.tsv" 140000 300 "0x$commits" "0x$count" \
        > "$out/live-bm$menu/ares.stdout" 2> "$out/live-bm$menu/ares.stderr"
    "${T64_TOKENIZER_PYTHON:-/Volumes/NVM/AI_Agent_Runtime/venvs/t64-lightning16k-tokenizer/bin/python}" \
        "$src/verify_live.py" "$repo" "$out" "$menu"
done
"${T64_TOKENIZER_PYTHON:-/Volumes/NVM/AI_Agent_Runtime/venvs/t64-lightning16k-tokenizer/bin/python}" \
    "$src/verify_live.py" "$repo" "$out"
