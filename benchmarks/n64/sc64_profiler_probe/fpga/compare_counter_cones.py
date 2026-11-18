"""Evaluate cuts to observed profiler setup cones, offline, with no bitstream.

Input is an exact known profiler RTL source. Output is area statistics and
optionally a new experimental RTL file. Original files are never rewritten.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

PINNED = {
    "80c9371cfc2f7a11e0787a62b81a059966c0611bd91602a6cbefe1ead4fe389b",
    "b100c1b920d2dc0e6214cd79a3ce93e91fb79c4749c50acf7d48270eeb1c1ceb",
}
SAT_COUNTERS = ("loss", "wait_total", "failure_total")


def replace_once(rtl, old, new):
    if rtl.count(old) != 1:
        raise ValueError(f"expected exactly one anchor: {old!r}")
    return rtl.replace(old, new)


def seq_cut(rtl):
    rtl = replace_once(rtl, " reg [15:0] sync_id;", " reg seq_nonzero;\n reg [15:0] sync_id;")
    rtl = replace_once(rtl, "byte_count<=0; seq<=0; loss<=0;",
                       "byte_count<=0; seq<=0; seq_nonzero<=0; loss<=0;")
    rtl = replace_once(rtl, "records<=0; seq<=0; loss<=0;",
                       "records<=0; seq<=0; seq_nonzero<=0; loss<=0;")
    rtl = replace_once(rtl, "seq<=seq+1'b1;",
                       "seq<=seq+1'b1; seq_nonzero<=seq!=32'hffffffff;")
    return replace_once(rtl, "!active && !busy && seq!=0", "!active && !busy && seq_nonzero")


def chunk_sum(q):
    """Four exact 8-bit increments, with explicit carries from old state."""
    return "{" + ", ".join(
        f"({q}[{i+7}:{i}]+( (&{q}[{i-1}:0]) ? 8'd1 : 8'd0))" if i else f"({q}[7:0]+8'd1)"
        for i in (24, 16, 8, 0)
    ) + "}"


def sat_cut(rtl):
    for q in SAT_COUNTERS:
        rtl = replace_once(rtl, " reg seq_nonzero;", f" reg {q}_full;\n reg seq_nonzero;")
        rtl, clears = re.subn(rf"\b{q}<=0;", f"{q}<=0; {q}_full<=0;", rtl)
        if clears != 2:
            raise ValueError(f"{q}: expected reset plus re-arm")
        rtl = replace_once(rtl, f"{q}!=32'hffffffff) {q}<={q}+1'b1;",
                           f"!{q}_full) begin {q}<={chunk_sum(q)}; "
                           f"{q}_full<=({q}==32'hfffffffe); end")
    return rtl


def share_byte_increment(rtl):
    # In the earlier strobe-update branches active && strobe is already
    # true. Instead of recomputing at window-end, use the same increment
    # after selecting old vs incremented bytes at the capture boundary.
    rtl = replace_once(rtl, "wire [31:0] final_bytes = byte_count + ((active && strobe) ? 32'd2 : 32'd0);",
                       "wire [31:0] incremented_bytes = byte_count + 32'd2;\n"
                       " wire [31:0] final_bytes = (active && strobe) ? incremented_bytes : byte_count;")
    if rtl.count("byte_count<=byte_count+2;") != 2:
        raise ValueError("unexpected raw/summary byte count update")
    return rtl.replace("byte_count<=byte_count+2;", "byte_count<=incremented_bytes;")


def formal():
    # One-step induction: arbitrary q and inc, old auxiliary state constrained
    # by its invariant. Reset/re-arm clears both q and auxiliary bits. This
    # checks the exact chunk expression used by the candidate generator.
    return f"""module proof(input [31:0] q, input inc, clear, nonzero, full);
 wire [31:0] base_sat = clear ? 0 : inc && q!=32'hffffffff ? q+1'b1 : q;
 wire [31:0] cand_sat = clear ? 0 : inc && !full ? {chunk_sum('q')} : q;
 wire next_full = clear ? 0 : inc && !full ? q==32'hfffffffe : full;
 wire [31:0] next_seq = clear ? 0 : inc ? q+1'b1 : q;
 wire [31:0] old_bytes = q + (inc ? 32'd2 : 32'd0);
 wire [31:0] new_bytes = inc ? (q+32'd2) : q;
 wire next_nonzero = clear ? 0 : inc ? q!=32'hffffffff : nonzero;
 always @* begin
   assume(full==(q==32'hffffffff));
   assume(nonzero==(q!=0));
   assert(base_sat==cand_sat);
   assert(old_bytes==new_bytes);
   assert(next_full==(cand_sat==32'hffffffff));
   assert(next_nonzero==(next_seq!=0));
 end
endmodule
"""


def run(work, cmd):
    process = subprocess.run(["yosys", "-Q", "-p", cmd], cwd=work, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
    if process.returncode:
        raise ValueError(process.stdout[-4500:])
    return process.stdout


def compare(source):
    raw = source.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha not in PINNED:
        raise ValueError("input must be one of the two exact audited RTL revisions")
    baseline = raw.decode()
    seq = seq_cut(baseline)
    both = sat_cut(seq)
    shared = share_byte_increment(baseline)
    joint = share_byte_increment(both)
    report = {
        "source_sha256": sha,
        "scope": "profiler-only MachXO2 primitive counts; not routed timing, packing or release",
        "yosys": subprocess.check_output(["yosys", "-V"], text=True).strip(),
        "counter_next_state_proof": False,
        "variants": {},
    }
    with TemporaryDirectory(prefix="sc64-counter-cones-") as tmp:
        work = Path(tmp)
        (work / "proof.sv").write_text(formal())
        proof = run(work, "read_verilog -formal -sv proof.sv; prep -top proof; "
                    "chformal -lower; sat -verify -prove-asserts -set-assumes")
        report["counter_next_state_proof"] = "SUCCESS" in proof
        if not report["counter_next_state_proof"]:
            raise ValueError("one-step counter induction did not succeed")
        for name, rtl in (("baseline", baseline), ("seq_only", seq), ("seq_plus_sat", both),
                          ("shared_byte_only", shared), ("joint", joint)):
            (work / "profiler.sv").write_text(rtl)
            run(work, "read_verilog -sv profiler.sv; synth_lattice -family xo2 "
                "-top n64_profiler; write_json profiler.json")
            cells = json.loads((work / "profiler.json").read_text())["modules"]["n64_profiler"]["cells"]
            report["variants"][name] = {
                "rtl_sha256": hashlib.sha256(rtl.encode()).hexdigest(),
                "cells": dict(Counter(c["type"] for c in cells.values())),
            }
    return report, {"shared_byte_only": shared, "joint": joint}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rtl", type=Path)
    parser.add_argument("--candidate", type=Path, help="write candidate experimental RTL to a new file")
    parser.add_argument("--candidate-variant", choices=("shared_byte_only", "joint"), default="shared_byte_only")
    args = parser.parse_args()
    report, candidates = compare(args.rtl)
    if args.candidate:
        with args.candidate.open("x") as dst:
            dst.write(candidates[args.candidate_variant])
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
