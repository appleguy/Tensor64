#!/usr/bin/env bash
# Portable, host-only regression for the four-slot raw profiler and v2 summary.
set -euo pipefail
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
t="/Volumes/NVM/AI_Agent_Runtime/tmp/sc64-profiler-summary-$$"
mkdir -p "$t"
python3 - "$dir/integrated_profiler_tb.sv" "$t/legacy_tb.sv" <<'PY'
from pathlib import Path
import sys
s = Path(sys.argv[1]).read_text()
r = [
 ('check(6,128); check(8,0); burst; repeat(18) step; check(6,128); check(8,1);',
  'check(6,4); check(8,124); burst; repeat(18) step; check(6,4); check(8,125);'),
 ('wr(0,2); burst; repeat(18) step; check(6,128); check(8,1);',
  'wr(0,2); burst; repeat(18) step; check(6,4); check(8,125);'),
 ('dut.first_loss==0 || dut.last_loss!=dut.first_loss',
  'dut.first_loss==0 || dut.last_loss<dut.first_loss'),
]
for old, new in r:
    assert s.count(old) == 1, f'legacy fixture drifted: {old[:35]}'
    s = s.replace(old, new)
Path(sys.argv[2]).write_text(s)
PY
iverilog -g2012 -s integrated_profiler_tb -o "$t/legacy" "$dir/n64_profiler.sv" "$t/legacy_tb.sv"
vvp "$t/legacy" | grep "integrated profiler unit PASS"
for windows in 8 10; do
  iverilog -g2012 -s summary_profiler_tb -Psummary_profiler_tb.WINDOWS="$windows" \
    -o "$t/summary" "$dir/n64_profiler.sv" "$dir/summary_profiler_tb.sv"
  vvp "$t/summary" | grep "4KiB multi-window summary PASS windows=$windows "
done
python3 "$dir/../test_probe.py"
echo "host-only FPGA-summary verifier PASS"
