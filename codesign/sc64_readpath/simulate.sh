#!/bin/bash
set -euo pipefail
# The upstream SC64 tree is supplied externally; do not modify it.
root=${SC64_SRC:?set SC64_SRC to the SC64 source tree}
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d /Volumes/NVM/AI_Agent_Runtime/tmp/sc64-read.XXXXXX)
python3 - "$root" "$tmp" "$here/fast-read.patch" "$here/stale-response-guard.patch" <<'PY'
import hashlib, pathlib, subprocess, sys
root, tmp, fast_patch, guard_patch = map(pathlib.Path, sys.argv[1:])
arbiter = root/'fw/rtl/memory/memory_arbiter.sv'
assert hashlib.sha256(arbiter.read_bytes()).hexdigest() == '494b84c2f6c1eca07315f79f576df7dea6fab3e20b0ef401d98cac4b71697c4e', 'unexpected memory arbiter'
source = root/'fw/profiler_experimental/baseline_pi.sv'
assert hashlib.sha256(source.read_bytes()).hexdigest() == 'cd856c47e00191edf0473df8380ecebd97706832d1d09fe41d3dce3d21633104', 'unexpected stock baseline'
stock = source.read_text()
active = stock.replace('module baseline_pi (', 'module n64_pi (', 1)
(tmp/'fw/rtl/n64').mkdir(parents=True)
(tmp/'fw/profiler_experimental').mkdir(parents=True)
(tmp/'fw/rtl/n64/n64_pi.sv').write_text(active)
(tmp/'fw/profiler_experimental/baseline_pi.sv').write_text(stock)
subprocess.run(['patch', '-d', str(tmp), '-p1', '-i', str(fast_patch)], check=True)
subprocess.run(['patch', '-d', str(tmp), '-p1', '-i', str(guard_patch)], check=True)
fast = (tmp/'fw/rtl/n64/n64_pi.sv').read_text()
stock = (tmp/'fw/profiler_experimental/baseline_pi.sv').read_text()
for name, s in [('fast', fast), ('stock', stock)]:
    for a,b in {
        'inout [15:0] n64_pi_ad': 'input [15:0] n64_pi_ad_in, output n64_pi_ad_oe_o, output [15:0] n64_pi_ad_out_o',
        "assign n64_pi_ad = n64_pi_ad_oe ? n64_pi_ad_out : 16'hZZZZ;": 'assign n64_pi_ad_oe_o = n64_pi_ad_oe; assign n64_pi_ad_out_o = n64_pi_ad_out;',
        'n64_pi_dq_in <= n64_pi_ad;': 'n64_pi_dq_in <= n64_pi_ad_in;',
    }.items():
        assert s.count(a) == 1
        s = s.replace(a,b)
    (tmp/(name+'.sv')).write_text(s)
PY
sv2v --top=pi_integration_tb "$root/fw/rtl/memory/mem_bus.sv" "$root/fw/rtl/n64/n64_reg_bus.sv" "$root/fw/rtl/n64/n64_scb.sv" "$root/fw/rtl/n64/n64_pi_fifo.sv" "$tmp/fast.sv" "$tmp/stock.sv" "$here/pi_read_tb.sv" > "$tmp/flat.v"
verilator --binary --timing -Wno-fatal --top-module pi_integration_tb --Mdir "$tmp/obj" "$tmp/flat.v" > "$tmp/build.log" 2>&1
"$tmp/obj/Vpi_integration_tb"

# The actual stock arbiter is used with a deliberately held SDRAM response.
sv2v --top=pi_arbiter_tb "$root/fw/rtl/memory/mem_bus.sv" "$root/fw/rtl/n64/n64_reg_bus.sv" "$root/fw/rtl/n64/n64_scb.sv" "$root/fw/rtl/n64/n64_pi_fifo.sv" "$root/fw/rtl/memory/memory_arbiter.sv" "$tmp/fast.sv" "$tmp/stock.sv" "$here/pi_arbiter_tb.sv" > "$tmp/arbiter.v"
verilator --binary --timing -Wno-fatal --top-module pi_arbiter_tb --Mdir "$tmp/arbiter-obj" "$tmp/arbiter.v" > "$tmp/arbiter-build.log" 2>&1
"$tmp/arbiter-obj/Vpi_arbiter_tb"

# Directed restarts and 10,000 deterministic real-arbiter readback bursts.
sv2v --top=pi_arbiter_stress_tb "$root/fw/rtl/memory/mem_bus.sv" "$root/fw/rtl/n64/n64_reg_bus.sv" "$root/fw/rtl/n64/n64_scb.sv" "$root/fw/rtl/n64/n64_pi_fifo.sv" "$root/fw/rtl/memory/memory_arbiter.sv" "$tmp/fast.sv" "$tmp/stock.sv" "$here/pi_arbiter_stress_tb.sv" > "$tmp/stress.v"
verilator --binary --timing -Wno-fatal --top-module pi_arbiter_stress_tb --Mdir "$tmp/stress-obj" "$tmp/stress.v" > "$tmp/stress-build.log" 2>&1
"$tmp/stress-obj/Vpi_arbiter_stress_tb" "+SEED=${SC64_STRESS_SEED:-6d624eb7}"
