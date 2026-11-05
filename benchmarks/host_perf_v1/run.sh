#!/bin/zsh -f
set -eu
setopt pipefail
cd "${0:A:h}"
mkdir -p build
src=(../n64/kernels/norm_quant.c ../n64/kernels/gemv_i4.c ../n64/kernels/student_v1_router.c ../n64/kernels/head_argmax.c)
common=(-std=c11 -Wall -Wextra -ffp-contract=off -fno-fast-math -dynamiclib)
clang "${common[@]}" -O2 "${src[@]}" -lm -o build/baseline.dylib
clang "${common[@]}" -O3 -mcpu=apple-m2 "${src[@]}" -lm -o build/native.dylib
clang -std=c11 -O3 -mcpu=apple-m2 -ffp-contract=off -fno-fast-math profile.c -o build/profile
clang -### "${common[@]}" -O3 -mcpu=apple-m2 "${src[@]}" -lm -o build/native.dylib 2> build/native-compiler-command.txt
otool -hv build/native.dylib > build/native-header.txt
otool -tvV build/native.dylib > build/native-disassembly.txt
build/profile build/baseline.dylib build/native.dylib | tee build/measurements.txt
