#!/usr/bin/env python3
"""Reproduce the SCO-513 source-derived head memory ledger; never a fit certificate."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
VOCABS = (8192, 12288, 16384, 24576, 32768)
RANKS = (64, 96, 128, 192, 256, None)
D = 512

def align(n: int, quantum: int) -> int:
    return ((n + quantum - 1) // quantum) * quantum

def matrix(rows: int, cols: int, padded: bool = True) -> dict:
    if not isinstance(rows, int) or not isinstance(cols, int) or rows <= 0 or cols <= 0 or rows % 32 or cols % 32:
        raise ValueError("source RSP paths require rows and columns in multiples of32")
    wire_cols = align(cols, 64) if padded else cols
    codes = rows * wire_cols // 2
    scales = (rows // 8) * ((cols + 63) // 64) * 2
    return dict(rows=rows, logical_cols=cols, wire_cols=wire_cols, codes_bytes=codes,
                scales_bytes=scales, payload_bytes=codes+scales,
                section_extent_bytes=align(codes,64)+align(scales,64))

def payload_row(vocab: int, rank: int | None) -> dict:
    dense = rank is None
    a = dict(payload_bytes=0, section_extent_bytes=0) if dense else matrix(rank,D)
    b = matrix(vocab,D if dense else rank)
    bc = matrix(vocab,D if dense else rank,False)
    r = 128 if dense else rank  # legacy dense e_state retains these unused arrays
    window = matrix(128,D if dense else rank)
    return {
        "evidence":"ANALYTIC",
        "vocab":vocab, "head":"dense" if dense else f"rank{rank}",
        "logical_rank":D if dense else rank,
        "legacy_ideal_head_bytes":vocab*D//2+vocab*D//256 if dense else (rank*(D+vocab)//2+rank*(D+vocab)//256),
        "a_payload_bytes":a["payload_bytes"],
        "b_padded_payload_bytes":b["payload_bytes"],
        "head_padded_payload_bytes":a["payload_bytes"]+b["payload_bytes"],
        "head_compact_payload_bytes":a["payload_bytes"]+bc["payload_bytes"],
        "head_padded_section_extent_bytes":a["section_extent_bytes"]+b["section_extent_bytes"],
        "rsp_macs_padded":vocab*D if dense else rank*D+vocab*b["wire_cols"],
        "rsp_macs_compact":vocab*D if dense else rank*D+vocab*(rank//64)*64,
        "cpu_tail_macs_compact":0 if dense else vocab*(rank%64),
        "mid_arrays_bytes":8*r,
        "logits_bytes":4*vocab,
        "q6_bytes":4*vocab,
        "raw_bytes_if_full_output":max(65536,4*vocab),
        "raw_guard_bytes":128,
        "named_output_buffers_total":8*vocab+max(65536,4*vocab)+128+8*r,
        "buffer_delta_vs_8k_current":8*(vocab-8192)+max(0,4*vocab-65536)+8*(r-128),
        "input_tiled_dense_payload_bytes":258*vocab,
        "input_proposed_rowpacked_payload_bytes":272*vocab,
        "stream128_single_payload_reservation":a["section_extent_bytes"]+window["section_extent_bytes"],
        "stream128_double_payload_reservation":a["section_extent_bytes"]+2*window["section_extent_bytes"],
        "stream128_window_payload_bytes":window["payload_bytes"],
        "streamed_B_or_dense_PI_bytes_per_token":b["payload_bytes"],
        "all_head_streamed_PI_bytes_per_token":a["payload_bytes"]+b["payload_bytes"],
        "tied_extra_input_macs":0 if dense else D*rank,
        "fit_qualified":False,
        "whole_peak_bytes":"UNKNOWN",
    }

def source_hashes() -> dict:
    contract=json.loads((HERE/"contract.json").read_text())
    return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in contract["source_hashes"]}

class ContractTests(unittest.TestCase):
    def test_source_pins(self):
        contract=json.loads((HERE/"contract.json").read_text())
        self.assertEqual(source_hashes(),contract["source_hashes"])

    def test_exact_16k_anchors(self):
        self.assertEqual(payload_row(16384,128)["head_padded_payload_bytes"],1089792)
        self.assertEqual(payload_row(16384,192)["head_padded_payload_bytes"],1634688)
        self.assertEqual(payload_row(16384,None)["head_padded_payload_bytes"],4227072)

    def test_rank96_three_different_values(self):
        row=payload_row(16384,96)
        self.assertEqual(row["legacy_ideal_head_bytes"],817344)
        self.assertEqual(row["head_compact_payload_bytes"],819392)
        self.assertEqual(row["head_padded_payload_bytes"],1081536)
        self.assertEqual(row["rsp_macs_padded"],2146304)
        self.assertEqual(row["cpu_tail_macs_compact"],524288)
        self.assertEqual(payload_row(16384,128)["head_padded_payload_bytes"]-row["head_padded_payload_bytes"],8256)

    def test_compact_tiled_address_extent(self):
        # Independent address rule from t64_mat_get_code; cover the32-column tail.
        addresses=set()
        rows,cols=32,96
        for r in range(rows):
            for c in range(cols):
                if c//64 == cols//64:
                    p=(cols//64)*(rows//8)*256+(r//8)*((cols%64)*4)+((c%64)//4)*16+(r%8)*2
                else:
                    p=((c//64)*(rows//8)+r//8)*256+((c%64)//4)*16+(r%8)*2
                addresses.update((p,p+1))
        self.assertEqual(addresses,set(range(rows*cols//2)))
        self.assertEqual(matrix(rows,cols,False)["scales_bytes"],16)

    def test_current_format_zero_is_nibble8(self):
        self.assertEqual((0x88 &15)-8,0)
        self.assertEqual(((0x88>>4)&15)-8,0)
        self.assertEqual((0x00 &15)-8,-8)

    def test_buffer_v_growth_and_dense_mid(self):
        self.assertEqual(payload_row(16384,128)["buffer_delta_vs_8k_current"],65536)
        self.assertEqual(payload_row(32768,128)["buffer_delta_vs_8k_current"],262144)
        self.assertEqual(payload_row(32768,None)["mid_arrays_bytes"],1024)

    def test_stream_window_and_header_scope(self):
        row=payload_row(16384,128)
        self.assertEqual(row["stream128_window_payload_bytes"],8256)
        self.assertEqual(row["stream128_single_payload_reservation"],41280)
        self.assertEqual(row["stream128_double_payload_reservation"],49536)
        self.assertEqual(64+128*8256,1056832) # HOST B-window file with one64B header

    def test_transposed_quantization_tile_not_equivalent(self):
        # A is r x512 with scales indexed(r//8,c//64).
        # One8x64 tile of A^T draws from eight distinct source scale tiles.
        source_scale_ids={(input_col//8,output_row//64)
                          for output_row in range(8) for input_col in range(64)}
        self.assertEqual(len(source_scale_ids),8)

    def test_all_grid_sections_aligned(self):
        for v in VOCABS:
            for r in RANKS:
                row=payload_row(v,r)
                self.assertEqual(row["head_padded_payload_bytes"],row["head_padded_section_extent_bytes"])
                self.assertEqual(row["head_padded_payload_bytes"]%64,0)
                self.assertFalse(row["fit_qualified"])

    def test_stretch_semantics(self):
        c=json.loads((HERE/"contract.json").read_text())
        self.assertEqual(c["budgets_bytes"]["rdram_physical"]-c["budgets_bytes"]["rdram_stretch"],31380)
        cells=c["champion"]["cells"]
        self.assertEqual(sum(x["stretch_margin"]>=0 for x in cells),3)
        self.assertFalse(any(x["fit_qualified"] for x in cells))
        for x in cells:
            expected=7924104+189440+272+(348160 if x["context"]==256 else 0)
            expected+=1089792 if x["head"]=="resident" else 0
            expected-=495360 if x["expert"]=="single" else 0
            self.assertEqual(x["bytes"],expected)
            self.assertEqual(x["stretch_margin"],8357228-x["bytes"])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=HERE)
    args=ap.parse_args()
    import io
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests))
    print(stream.getvalue(),end="")
    if not result.wasSuccessful():
        raise SystemExit(1)
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[payload_row(v,r) for v in VOCABS for r in RANKS]
    dest=args.out/"matrix_payloads.csv"
    with dest.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    validation={"schema":"tensor64-headrank-memory-validation-v2","evidence":"HOST arithmetic/source tests only",
                "tests_run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),
                "source_hashes":source_hashes(),
                "contract_sha256":hashlib.sha256((HERE/"contract.json").read_bytes()).hexdigest(),
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "matrix_sha256":hashlib.sha256(dest.read_bytes()).hexdigest(),
                "rows":len(rows),"physical_runs":0,"fit_qualified":False}
    (args.out/"validation.json").write_text(json.dumps(validation,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:validation[k] for k in ("tests_run","rows","contract_sha256","matrix_sha256")}))
if __name__=="__main__":
    main()
