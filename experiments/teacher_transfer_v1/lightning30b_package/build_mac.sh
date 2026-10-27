#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PKG="$ROOT/experiments/teacher_transfer_v1/lightning30b_package"
OUT_DIR="${1:-/Volumes/NVM/AI_Agent_Runtime/tmp/t64-lanes/pipeline-engineer/build}"
CXX="${CXX:-c++}"
mkdir -p "$OUT_DIR"
pkg-config --exists llama || { echo "llama.cpp Homebrew pkg-config package is required" >&2; exit 1; }
pkg-config --exists ggml || { echo "ggml Homebrew pkg-config package is required" >&2; exit 1; }
read -r -a LLAMA_CFLAGS <<< "$(pkg-config --cflags llama) $(pkg-config --cflags ggml)"
LLAMA_LIBDIR="$(pkg-config --variable=libdir llama)"
GGML_LIBDIR="$(pkg-config --variable=libdir ggml)"
LLAMA_LIBS=("-L$LLAMA_LIBDIR" "-L$GGML_LIBDIR" -lllama -lggml -lggml-base)

"$CXX" -std=c++17 -O2 -Wall -Wextra -Wpedantic -I"$PKG/src" "${LLAMA_CFLAGS[@]}" \
  "$PKG/src/cache_writer.cpp" "$PKG/src/cache_math.cpp" "${LLAMA_LIBS[@]}" -o "$OUT_DIR/cache_writer"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Wpedantic -I"$PKG/src" "${LLAMA_CFLAGS[@]}" \
  "$PKG/src/teacher_nll_reference.cpp" "$PKG/src/cache_math.cpp" "${LLAMA_LIBS[@]}" -o "$OUT_DIR/teacher_nll_reference"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Wpedantic -I"$PKG/src" "${LLAMA_CFLAGS[@]}" \
  "$PKG/tests/make_tiny_fixture_inputs.cpp" "${LLAMA_LIBS[@]}" -o "$OUT_DIR/make_tiny_fixture_inputs"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Wpedantic -I"$PKG/src" \
  "$PKG/tests/cache_math_test.cpp" "$PKG/src/cache_math.cpp" -o "$OUT_DIR/cache_math_test"
echo "built CPU-capable tools under $OUT_DIR"
