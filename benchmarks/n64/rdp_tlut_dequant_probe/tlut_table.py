#!/usr/bin/env python3
"""RDP TLUT dequant table from a probe log: exactness, Mtexel/s, MB/s, RDRAM bytes/weight vs RSP unpack.

usage: tlut_table.py LOG     exit 0 iff both copy-mode rows are exact
"""
import sys
from pathlib import Path

RSP_MHZ, RSP_UNPACK_CYC_PER_MAC = 62.5, 0.518          # MEASURED-PHYS W4 ScaledGemv_Batch (Tick anchor)
RSP_WEIGHTS_PER_S = RSP_MHZ * 1e6 / RSP_UNPACK_CYC_PER_MAC
RSP_DMA_BACK = 2                                        # RSP must DMA the 16-bit result back in from RDRAM


def parse(text):
    rows = []
    for line in text.splitlines():
        if line.startswith("T64TLUT,RUN,"):
            kv = dict(x.split("=", 1) for x in line.strip().split(",")[2:])
            n = int(kv["texels"])
            rows.append({"mode": kv["mode"], "fmt": kv["fmt"], "exact": kv["mismatch"] == "0", "mismatch": int(kv["mismatch"]),
                         "mtexel_s": int(kv["ktexel_s"]) / 1e3, "out_MBps": int(kv["out_kBps"]) / 1e3,
                         "rdram_B_per_w": (int(kv["rdram_rd_bytes"]) + int(kv["rdram_wr_bytes"])) / n + RSP_DMA_BACK})
    return rows


def markdown(rows):
    s = ["| mode | codes | exact | Mtexel/s | out MB/s | RDRAM B/weight (RDP + RSP re-read) | vs RSP unpack 120.7 Mw/s |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        s.append(f"| {r['mode']} | {r['fmt']} | {'y' if r['exact'] else 'n (%d)' % r['mismatch']} | {r['mtexel_s']:.1f} | "
                 f"{r['out_MBps']:.1f} | {r['rdram_B_per_w']:.1f} (RSP W4 0.5, W8 1.0) | {r['mtexel_s'] * 1e6 / RSP_WEIGHTS_PER_S:.2f}x |")
    return "\n".join(s)


if __name__ == "__main__":
    rows = parse(Path(sys.argv[1]).read_text(errors="replace"))
    print(markdown(rows))
    copies = [r for r in rows if r["mode"] == "copy"]
    raise SystemExit(0 if len(copies) == 2 and {r["fmt"] for r in copies} == {"ci4", "ci8"}
                     and all(r["exact"] for r in copies) else 1)
