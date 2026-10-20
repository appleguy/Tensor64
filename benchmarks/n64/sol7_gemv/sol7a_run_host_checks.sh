#!/bin/sh
# Standalone SOL7-A host oracle and adapter regression, no console operations.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/../../.." && pwd)
OUT='/Volumes/NVM/AI Agent Runtime/tmp/sol7'
cd "$ROOT"
./scripts/check_upstream_main_only.sh
mkdir -p "$OUT"
cc -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
    -fno-omit-frame-pointer \
    "$HERE/sol7_layout.c" "$HERE/sol7a_tile_adapter.c" \
    "$HERE/sol7a_adapter_host_test.c" -o "$OUT/sol7a_adapter_host_san"
"$OUT/sol7a_adapter_host_san"
cc -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
    -fno-omit-frame-pointer "$HERE/sol7_layout.c" "$HERE/sol7_host_test.c" \
    -o "$OUT/sol7a_affine_math_san"
"$OUT/sol7a_affine_math_san"
