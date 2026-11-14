#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=$(mktemp -d /Volumes/NVM/AI_Agent_Runtime/tmp/t64-sc64.XXXXXX)
cc -std=c99 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -g "$here/transport.c" "$here/../c_reader/row_reader.c" "$here/test_transport.c" -o "$out/test"
"$out/test"
bin=${N64_INST:-"$HOME/.local/share/n64-toolchain"}/bin
"$bin/mips64-elf-gcc" -std=c99 -O2 -march=vr4300 -mtune=vr4300 -mabi=o64 -Wall -Wextra -Werror -pedantic -fstack-usage -ffunction-sections -fdata-sections -c "$here/transport.c" -o "$out/transport.o"
"$bin/mips64-elf-size" -A "$out/transport.o"
cat "$out/transport.su"
"$bin/mips64-elf-readelf" -h "$out/transport.o" | grep -E 'Class:|Data:|Machine:|Flags:'
