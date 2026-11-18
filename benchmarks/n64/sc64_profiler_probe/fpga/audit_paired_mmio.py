"""Test paired reads on isolated PI/profiler RTL. No FPGA build or I/O."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
TOP = "pi_profiler_paired_read_tb"
PHASES = (0, 2, 4, 6, 8)  # ns after falling edge of the 100 MHz synthetic clock
INPUTS = ["memory/mem_bus.sv"] + [f"n64/{name}.sv" for name in (
    "n64_reg_bus", "n64_scb", "n64_pi_fifo", "n64_profiler", "n64_pi")]
SPLIT = (
    ("inout [15:0] n64_pi_ad",
     "input [15:0] n64_pi_ad_in, output n64_pi_ad_oe_o, output [15:0] n64_pi_ad_out_o"),
    ("assign n64_pi_ad = n64_pi_ad_oe ? n64_pi_ad_out : 16'hZZZZ;",
     "assign n64_pi_ad_oe_o = n64_pi_ad_oe; assign n64_pi_ad_out_o = n64_pi_ad_out;"),
    ("n64_pi_dq_in <= n64_pi_ad;", "n64_pi_dq_in <= n64_pi_ad_in;"),
)
ALIAS = (".mmio_addr(reg_bus.address[5:0]),",
         ".mmio_addr(reg_bus.address[5:0] == 6'h06 ? 6'h08 : reg_bus.address[5:0]),")
PASS = "paired profiler MMIO PASS words=132 records=4 loss=124"


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"source anchor not unique: {old}")
    return source.replace(old, new)


def command(*args, check=True):
    return subprocess.run(args, check=check, capture_output=True, text=True, timeout=30)


def audit(rtl):
    inputs = [rtl / f for f in INPUTS]
    source = inputs[-1].read_text()
    # sv2v's flattened inout drove the test pin but failed to feed it back.
    # Split only the top bidirectional pin into input/data/OE; the testbench
    # resolves pad/host drives using real tri-state wiring. Do not change logic.
    for old, new in SPLIT:
        source = once(source, old, new)
    tb = HERE / (TOP + ".sv")
    with tempfile.TemporaryDirectory(prefix="t64-pi-mmio-") as tmp:
        p = Path(tmp)

        def flatten(text):
            host_pi = p / "host_pi.sv"
            host_pi.write_text(text)
            verilog = p / "dut.v"
            verilog.write_text("`timescale 1ns/1ps\n" +
                               command("sv2v", "--top=" + TOP, *inputs[:-1], host_pi, tb).stdout)
            return verilog

        def simulate(path, phase):
            executable = p / "test.out"
            command("iverilog", "-g2012", "-s", TOP, f"-P{TOP}.PHASE_NS={phase}",
                    "-o", executable, path)
            return command("vvp", executable, check=False)

        good = flatten(source)
        for phase in PHASES:
            result = simulate(good, phase)
            if result.returncode or PASS not in result.stdout or "fatal" in result.stdout.lower():
                raise ValueError(f"good fixture failed at phase {phase}: {result.stdout} {result.stderr}")
        negative = simulate(flatten(once(source, *ALIAS)), 0).stdout
        if (PASS in negative or
                "addr=1fff0104 low=5 high=5 got=1234007c expected=12340004" not in negative):
            raise ValueError(f"adjacent-loss negative control not detected: {negative}")
    return dict(
        input_sha256={k: hashlib.sha256(f.read_bytes()).hexdigest() for k, f in zip(INPUTS, inputs)},
        pin_phase_ns_after_clk_falling=list(PHASES), synthetic_dut_clk_mhz=100,
        read_low_and_high_cycles_each=list(range(5, 13)), stock_memory_halfwords_per_phase=256,
        words_per_phase=132, raw_records=4, raw_loss=124,
        alias_control="rejected: got 0x1234007c vs expected 0x12340004",
        status="ISOLATED_RTL_TB_PASS_NOT_ROUTED_OR_PHYSICAL",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rtl", type=Path, nargs="+", help="local retained fw/rtl directory or directories")
    args = p.parse_args()
    print(json.dumps([audit(path) for path in args.rtl], indent=2))


if __name__ == "__main__":
    main()
