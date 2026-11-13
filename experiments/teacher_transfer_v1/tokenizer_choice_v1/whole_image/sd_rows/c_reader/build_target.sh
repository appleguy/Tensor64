#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
bin=${N64_INST:-"$HOME/.local/share/n64-toolchain"}/bin
out=$(mktemp -d /Volumes/NVM/AI_Agent_Runtime/tmp/t64-sd-target.XXXXXX)
"$bin/mips64-elf-gcc" -std=c99 -O2 -march=vr4300 -mtune=vr4300 -mabi=o64 -Wall -Wextra -Werror -pedantic -fstack-usage -ffunction-sections -fdata-sections -c "$here/row_reader.c" -o "$out/row_reader.o"
"$bin/mips64-elf-size" -A "$out/row_reader.o"
cat "$out/row_reader.su"
"$bin/mips64-elf-readelf" -h "$out/row_reader.o" | grep -E 'Class:|Data:|Machine:|Flags:'
printf 'Output: %s\n' "$out"
