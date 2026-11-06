#!/bin/bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd -- "$src/../../.." && pwd -P)
out=${1:?usage: build_live.sh OUTPUT_DIR}
case "$out" in /Volumes/NVM/Tensor64-Private/*) ;; *) exit 2;; esac
g1=/Volumes/NVM/Tensor64-Private/working/sco292_l110_historical_256_builds_native_20261101/build_1
mkdir -p "$out/live" "$out/g1/build/obj/fsroot"
cp "$g1/manifest.json" "$out/g1/manifest.json"
for name in e2e_core.o rsp_scaled_i4.o rsp_attention_kv.o; do
    cp "$g1/build/obj/$name" "$out/g1/build/obj/$name"
    cmp "$g1/build/obj/$name" "$out/g1/build/obj/$name"
done
cp "$g1/build/obj/fsroot/weights.bin" "$out/g1/build/obj/fsroot/weights.bin"
cmp "$g1/build/obj/fsroot/weights.bin" "$out/g1/build/obj/fsroot/weights.bin"
clang -std=c11 -O2 -mcpu=apple-m2 -I"$out/assets" -I"$src" "$src/tokenizer.c" "$src/test_tokenizer.c" -o "$out/tokenizer_test"
"${T64_TOKENIZER_PYTHON:-/Volumes/NVM/AI_Agent_Runtime/venvs/t64-lightning16k-tokenizer/bin/python}" "$src/verify_tokenizer.py" "$repo" \
    /Volumes/NVM/Tensor64-Private/working/t64q1/data_nr/tokenizer/tokenizer.json "$out/tokenizer_test" "$out/tokenizer-proof.json" > "$out/tokenizer-test.txt"
make -C "$out/live" -f "$src/Makefile" -j2 "N64_INST=${N64_INST:-$HOME/.local/share/n64-toolchain}" \
    "SOURCE_DIR=$src" "ASSET_DIR=$out/assets" "PROJECT_ROOT=$repo" "G1_BUILD=$out/g1" DEMO_L110=1 all > "$out/live-build.stdout" 2> "$out/live-build.stderr"
# Package all rows used by this fixed menu with the unchanged CPU generation
# core; the historical five-prompt sparse package cannot serve new prompts.
clang -O2 -mcpu=apple-m2 -std=c11 -fno-fast-math -ffp-contract=off -DE_CTX_CFG=256 \
    -I"$out/assets" -I"$src" -I"$repo/benchmarks/n64/e2e_decoder_v1" \
    "$src/pack_rows.c" "$src/tokenizer.c" "$repo/benchmarks/n64/e2e_decoder_v1/e2e_core.c" \
    -lm -o "$out/pack_rows"
"$out/pack_rows" "$out/g1/build/obj/fsroot/weights.bin" \
    /Volumes/NVM/Tensor64-Private/working/t64q1/engram_tables_l110.bin \
    "$out/menu_rows.bin" > "$out/row-package.txt"
dd if="$out/menu_rows.bin" \
    of="$out/live/convention_demo.z64" bs=4096 seek=2048 conv=notrunc status=none
"${N64_INST:-$HOME/.local/share/n64-toolchain}/bin/mips64-elf-nm" -n "$out/live/obj/convention_demo.elf" > "$out/live-symbols.txt"
zhash "$out/live/convention_demo.z64" > "$out/live-rom.sha256"
printf '%s\n' "Built live L110 shell: $out/live/convention_demo.z64"
