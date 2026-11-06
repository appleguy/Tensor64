#!/bin/bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd -- "$src/../../.." && pwd -P)
out=${1:?usage: build.sh ABSOLUTE_OUTPUT_DIR}
case "$out" in /Volumes/NVM/Tensor64-Private/*) ;; *) printf '%s\n' 'Output must be under Tensor64-Private' >&2; exit 2;; esac
mkdir -p "$out/assets-tool" "$out/rom"
# Shared read-only decoder/identity validator, copied unchanged outside Git.
cp "$repo/tools/demo_video_v1/capture.go" "$src/assets.go" "$out/assets-tool/"
go run "$out/assets-tool/assets.go" "$out/assets-tool/capture.go" "$repo" "$src/replay_manifest.json" "$out/assets"
clang -std=c11 -O1 -g -mcpu=apple-m2 -Wall -Wextra -Werror -fsanitize=address,undefined \
    -I"$src" -I"$out/assets" "$src/demo.c" "$src/relay.c" "$src/test_demo.c" -o "$out/test_demo"
"$out/test_demo" > "$out/host-test.txt"
make -C "$out/rom" -f "$src/Makefile" -j2 \
    "N64_INST=${N64_INST:-$HOME/.local/share/n64-toolchain}" \
    "SOURCE_DIR=$src" "ASSET_DIR=$out/assets" "PROJECT_ROOT=$repo" all > "$out/build.stdout" 2> "$out/build.stderr"
"${N64_INST:-$HOME/.local/share/n64-toolchain}/bin/mips64-elf-nm" -n "$out/rom/obj/convention_demo.elf" > "$out/symbols.txt"
"${N64_INST:-$HOME/.local/share/n64-toolchain}/bin/mips64-elf-objdump" -d "$out/rom/obj/demo.o" > "$out/vr4300-disassembly.txt"
zhash "$out/rom/convention_demo.z64" > "$out/rom.sha256"
printf '%s\n' "Built unbound shell: $out/rom/convention_demo.z64"
