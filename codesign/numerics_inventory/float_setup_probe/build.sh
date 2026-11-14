#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
python3 codesign/numerics_inventory/float_setup_probe/verify_sources.py
T="${N64_INST:-$HOME/.local/share/n64-toolchain}/bin/mips64-elf"
D="${OUT_DIR:-/Volumes/NVM/Tensor64-Private/working/float-setup-probe}"
mkdir -p "$D"
S=codesign/numerics_inventory/float_setup_probe
"$T-gcc" --version | head -1 > "$D/provenance.txt"
printf '%s\n' 'mips64-elf-gcc -march=vr4300 -mtune=vr4300 -mabi=o64 -std=gnu17 -O2 -fno-fast-math -ffp-contract=off -fstack-usage -c probe.c' >> "$D/provenance.txt"
"$T-gcc" -march=vr4300 -mtune=vr4300 -mabi=o64 -std=gnu17 -O2 -fno-fast-math -ffp-contract=off -fstack-usage -c "$S/probe.c" -o "$D/probe.o"
"$T-objdump" -dr "$D/probe.o" > "$D/probe.asm"
"$T-objdump" -f "$D/probe.o" >> "$D/provenance.txt"
"$T-size" -A "$D/probe.o" >> "$D/provenance.txt"
cat "$D/probe.su" >> "$D/provenance.txt"
shasum -a 256 "$S/probe.c" "$D/probe.o" "$D/probe.asm" >> "$D/provenance.txt"
cat "$D/provenance.txt"
