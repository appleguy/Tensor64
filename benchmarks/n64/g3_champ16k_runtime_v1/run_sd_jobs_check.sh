#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
work=$(mktemp -d /Volumes/NVM/AI_Agent_Runtime/tmp/g3-sd-jobs.XXXXXXXX)
python3 - "$repo/benchmarks/n64/heldout_x5_v6/x5v6_main.c" "$work/production_sd_functions.h" <<'PY'
import sys
s=open(sys.argv[1]).read()
def take(a,b):
    assert s.count(a)==1 and s.count(b)==1
    return s[s.index(a):s.index(b)]
open(sys.argv[2],'w').write(take('static void sd_compute_lbas(', '#if X5V6_SD_BRAM\n/* Raw asynchronous') + take('static bool sd_service(bool force) {', '#if !X5V6_ENGRAM_REAL\n/* Engram stand-in'))
PY
cp "$here/input_row.h" "$work/g3_input_row.h"
mkdir -p "$work/benchmarks/n64/heldout_x5_v6" "$work/benchmarks/n64/kernels"
cp "$repo/benchmarks/n64/heldout_x5_v6/"{x5v6_engram.h,x5v6_engram_real.h} "$work/benchmarks/n64/heldout_x5_v6/"
cp "$repo/benchmarks/n64/kernels/t64_kernels.h" "$work/benchmarks/n64/kernels/"
python3 "$here/configure_sol11.py" "$work/benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h" "${G3_SD_BASE:-8192}"
cc -O2 -std=c11 -I "$work" -I "$here" -I "$work/benchmarks/n64/heldout_x5_v6" -I "$repo/benchmarks/n64/heldout_x5_v6" "$here/test_sd_jobs.c" -o "$work/test"
"$work/test" "$@"
