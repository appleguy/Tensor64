#!/usr/bin/env python3
"""Low-bit RSP format table from a bench log (Ares or console): exactness, cycles per 8 MACs, Tick ms/token.

usage: lowbit_table.py LOG [--json]
Also checks the MPEG opcode dumps against the Ares oracle below; on silicon a mismatch is the finding.
"""
from __future__ import annotations

import argparse, json, sys, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
# Bypass codesign/event_sim/__init__.py (pulls simpy for the engine); the pricing modules are pure Python.
for _n, _p in (("codesign", ROOT / "codesign"), ("codesign.event_sim", ROOT / "codesign" / "event_sim")):
    if _n not in sys.modules:
        sys.modules[_n] = types.ModuleType(_n); sys.modules[_n].__path__ = [str(_p)]
from codesign.event_sim import checkpoint_tick as ct  # noqa: E402
from codesign.event_sim import quant_decode_cost as qdc  # noqa: E402

SLAB_MACS = 1024
# variant -> (format, bits/weight incl. in-stream exponents, Tick scale group, kernel note)
VARIANTS = {
    "w16": ("int16 Q15", 16, "row", "lqv"),
    "w8_lpv": ("int8", 8, "row", "lpv"),
    "w8_luv": ("uint8", 8, "row", "luv"),
    "w4_serial": ("uint4", 4, 32, "vmudl unpack interleaved with MACs (old)"),
    "w4_grouped": ("uint4", 4, 32, "vmudl unpack interleaved with MACs (old)"),
    "w4_swpipe": ("uint4", 4, 32, "vmudl unpack interleaved with MACs (old)"),
    "w4_dualfill": ("uint4", 4, 32, "vmudl unpack interleaved with MACs (old)"),
    "w4_bat": ("uint4", 4, 32, "vmudl unpack per 16-col batch, vsar spill"),
    "w4_xd": ("uint4", 4, 32, "in-place luv fields, radix-folded x, 1 vand/2 cols"),
    "w2_xd": ("uint2", 2, 32, "in-place luv fields, radix-folded x, 3 vand/4 cols"),
    "w3_vcc": ("uint3", 3, 32, "2-bit in-place plane + hi bit via scalar ctc2 VCC, vmrg"),
    "t_vcc": ("ternary 2-bit masks", 2, "row", "scalar lhu+ctc2 P/N masks, 2 vmrg/col"),
    "t5_bat": ("ternary 5 trits/byte", 1.625, "row", "luv + vmudl base-3 magic split, x folded"),
    "w4_cmp": ("companded 4-bit s*(abs(s)+4)", 4, 32, "vsub/vabs/vadd/vmudh decode per batch"),
    "w4_bfp": ("uint4 + 2^e per 32 cols", 4.5, "row", "per-batch vmudh by 2^e (block float)"),
}
EXACT_REQUIRED = {"w4_bat", "w4_xd", "w2_xd", "w3_vcc", "t_vcc", "t5_bat", "w4_cmp", "w4_bfp", "w16", "w8_lpv", "w8_luv"}


def parse(text: str) -> dict:
    out = {"kernels": {}, "mpeg": {}, "mpeg_in": {}, "mpeg_time": None}
    for line in text.splitlines():
        if not line.startswith("T64BENCH,"):
            continue
        f = line.strip().split(",")
        kv = dict(x.split("=", 1) for x in f[2:] if "=" in x)
        if f[1] == "KERNEL":
            out["kernels"][kv["variant"]] = {"cyc_slab": int(kv["rsp_cyc_per_slab_x1000"]) / 1000,
                                             "max_err": float(kv["max_err"]), "errors": int(kv["errors"])}
        elif f[1] == "MPEG":
            out["mpeg"][kv["case"]] = {k: [int(kv[k][i:i + 4], 16) for i in range(0, 32, 4)] for k in ("vd", "hi", "md", "lo")}
        elif f[1] == "MPEGIN":
            out["mpeg_in"][kv["reg"]] = [int(kv["val"][i:i + 4], 16) for i in range(0, 32, 4)]
        elif f[1] == "MPEGTIME":
            out["mpeg_time"] = int(kv["rsp_cyc_per_loop_x1000"]) / 1000 / int(kv["ops_per_loop"])
    return out


def s16(v): return (v & 0xFFFF) - ((v & 0x8000) << 1)
def sclamp16(v): return max(-32768, min(32767, v))
def sext48(v): v &= (1 << 48) - 1; return v - (1 << 48) if v >> 47 else v


def mpeg_oracle(v1, v2, v3):
    """Ares interpreter-vpu.cpp VMULQ/VMACQ/VRNDP/VRNDN, replaying generate.py mpeg_post() (vmudh C*1 before rnd cases)."""
    res, acc = {}, [0] * 8
    def dump(vd): return {"vd": [x & 0xFFFF for x in vd], "hi": [(a >> 32) & 0xFFFF for a in acc],
                          "md": [(a >> 16) & 0xFFFF for a in acc], "lo": [a & 0xFFFF for a in acc]}
    vd = []
    for n in range(8):
        p = s16(v1[n]) * s16(v2[n])
        if p < 0: p += 31
        acc[n] = sext48(p << 16); vd.append(sclamp16(p >> 1) & ~15)
    res["vmulq"] = dump(vd)
    vd = []
    for n in range(8):
        p = acc[n] >> 16
        p = (p & 0xFFFFFFFF) - ((p & 0x80000000) << 1)
        if p < 0 and not p & 32: p += 32
        elif p >= 32 and not p & 32: p -= 32
        acc[n] = sext48(p << 16); vd.append(sclamp16(p >> 1) & ~15)
    res["vmacq"] = dump(vd)
    for name, pos, sh in (("vrndp", True, 0), ("vrndn", False, 0), ("vrndp16", True, 16), ("vrndn16", False, 16)):
        vd = []
        for n in range(8):
            a = sext48(s16(v3[n]) << 16)
            if (a >= 0) == pos: a = sext48(a + (s16(v2[n]) << sh))
            acc[n] = a; vd.append(sclamp16(a >> 16))
        res[name] = dump(vd)
    return res


def mpeg_check(log: dict) -> dict:
    if not log["mpeg"]:
        return {}
    exp = mpeg_oracle(*(log["mpeg_in"][r] for r in ("v01", "v02", "v03")))
    return {c: ("match" if log["mpeg"].get(c) == exp[c] else
                "DIFF " + ",".join(f"{k}{n}" for k in exp[c] for n in range(8) if log["mpeg"][c][k][n] != exp[c][k][n]))
            for c in exp}


def falcon():
    return next(g for g in ct.load_geometries().values() if g.model_type == "falcon_h1")


def tick_ms(g, variant: str, cyc_per_mac: float) -> dict:
    """Price a measured kernel in Tick: register a format, override its RSP cycles/MAC (+ Tick's group epilogue)."""
    _, bits, group, _ = VARIANTS[variant]
    name = "lowbit_" + variant
    qdc.FORMATS[name] = {"cycles": None, "cycles_label": "SIM-ARES", "bits": bits, "scale_bytes": 2,
                         "group": group, "lut": 0, "note": variant}
    old_wf, old_cyc = qdc.WEIGHT_FORMATS, qdc.rsp_cycles_per_mac
    qdc.WEIGHT_FORMATS = tuple(old_wf) + (name,)
    epi = (lambda i: qdc.T_EPI64) if group == 32 else (lambda i: qdc.T_EPI64 * 64 / i)
    qdc.rsp_cycles_per_mac = lambda f, i=256: (cyc_per_mac + epi(i), "SIM-ARES") if f == name else old_cyc(f, i)
    try:
        r = qdc.token_row(g, name)
    finally:
        qdc.WEIGHT_FORMATS, qdc.rsp_cycles_per_mac = old_wf, old_cyc
        del qdc.FORMATS[name]
    return {k: r[k] for k in ("token_ms_overlap", "rsp_ms", "pi_ms", "bound_by")}


def table(log: dict) -> list[dict]:
    g, rows = falcon(), []
    for v, (fmt, bits, group, note) in VARIANTS.items():
        k = log["kernels"].get(v)
        if not k:
            continue
        cpm = k["cyc_slab"] / SLAB_MACS
        rows.append({"variant": v, "format": fmt, "bits": bits, "exact": k["errors"] == 0, "max_err": k["max_err"],
                     "cyc_per_8mac": round(cpm * 8, 3), **{a: (round(b, 1) if isinstance(b, float) else b)
                                                         for a, b in tick_ms(g, v, cpm).items()}, "kernel": note})
    return rows


def markdown(rows, mc, mt) -> str:
    s = ["| variant | format | bits/w | exact | Ares cyc/8 MACs | Tick ms/token (RSP / PI, bound) | kernel |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        s.append(f"| {r['variant']} | {r['format']} | {r['bits']} | {'y' if r['exact'] else 'n (max_err %g)' % r['max_err']} "
                 f"| {r['cyc_per_8mac']} | {r['token_ms_overlap']} ({r['rsp_ms']} / {r['pi_ms']}, {r['bound_by'][:-3]}) | {r['kernel']} |")
    if mc:
        s.append("")
        s.append(f"MPEG ops: {mt:.3f} RSP cyc/op issue (128-op loop); vs Ares oracle: " + "; ".join(f"{c} {v}" for c, v in mc.items()))
    return "\n".join(s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    log = parse(a.log.read_text(errors="replace"))
    rows, mc = table(log), mpeg_check(log)
    print(json.dumps({"rows": rows, "mpeg": mc, "mpeg_cyc_per_op": log["mpeg_time"]}, indent=1) if a.json
          else markdown(rows, mc, log["mpeg_time"] or 0))
    bad = [r["variant"] for r in rows if r["variant"] in EXACT_REQUIRED and not r["exact"]]
    return 1 if bad or any(v != "match" for v in mc.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
