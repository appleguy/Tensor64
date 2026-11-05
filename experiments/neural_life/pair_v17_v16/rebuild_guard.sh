#!/bin/bash
# Read-only source snapshot; builds never overwrite the accepted ROM or source.
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  printf 'usage: %s SOURCE_ROOT OUTPUT_ROOT [SOURCE_REVISION]\n' "$0" >&2
  exit 2
fi
src=$1
out=$2
revision=${3:-}
scratch=$(mktemp -d /Volumes/NVM/AI_Agent_Runtime/tmp/t31-v16-guard.XXXXXX)
mkdir -p "$scratch/experiments/neural_life/filesystem" "$scratch/benchmarks/n64" "$out"
copy_source() {
  if [ -n "$revision" ]; then
    git -C "$src" show "$revision:$1" > "$scratch/$1"
  else
    cp "$src/$1" "$scratch/$1"
  fi
}
for file in Makefile main.c weights.h filesystem/readme.txt; do
  copy_source "experiments/neural_life/$file"
done
if [ -z "$revision" ]; then
  for file in fine_world.h rsp_fine.h; do
    copy_source "experiments/neural_life/$file"
  done
fi
for file in crash_recovery.c crash_recovery.h sc64aux.c sc64aux.h hardware_telemetry.h; do
  copy_source "benchmarks/n64/$file"
done
printf '%s\n' "$scratch" > "$out/scratch_path.txt"
cd "$scratch/experiments/neural_life"
cat > guard-debug-path.mk <<'MAKE'
# Restore the historical debug filename after the NVM directory rename.
# The pinned executable payload is already byte-identical without this flag.
override CFLAGS += -fdebug-prefix-map="/Volumes/NVM/AI_Agent_Runtime"="/Volumes/NVM/AI Agent Runtime"
MAKE
make -f Makefile -f guard-debug-path.mk N64_INST=/Users/tech/.local/share/n64-toolchain \
  BUILD_DIR=build-cells-v16 ROM_NAME=neural_life_cells_v16 \
  LIFE_HIRES=1 LIFE_CPU_ART=1 LIFE_COMPACT_VIDEO=1 \
  LIFE_CPU_CACHED_FB=1 LIFE_MICRODOMAINS=1 LIFE_CLEAN_ART=1 \
  LIFE_SEPARATE_CADENCE=1 LIFE_MACRO_PERIOD=3 LIFE_MICRO_PERIOD=2 \
  LIFE_VERSION_TAG=16 LIFE_VERSION_CELLS=1 LIFE_FILAMENTS=0 \
  LIFE_FINE_WORLD=0 LIFE_CAPTURE_PIXELS=0 V=1 \
  > "$out/build.stdout.txt" 2> "$out/build.stderr.txt"
cp neural_life_cells_v16.z64 "$out/"
cp build-cells-v16/neural_life_cells_v16.elf "$out/"
/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-size -G \
  build-cells-v16/neural_life_cells_v16.elf > "$out/size.txt"
/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-gcc --version > "$out/compiler.txt"
/Users/tech/.local/bin/zhash "$out/neural_life_cells_v16.z64" > "$out/rom_hash.txt"
printf 'Guard build evidence: %s\n' "$out"
expected=5cf3adf7b396c4e508a5b9a63b80161e3b3bb36c47458508ba2ea512aad17426
read -r actual rest < "$out/rom_hash.txt"
if [ "$actual" != "$expected" ]; then
  printf 'FAIL: V16 hash differs from accepted ROM.\n' >&2
  exit 3
fi
printf 'PASS: accepted V16 hash reproduced.\n'
