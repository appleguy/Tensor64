#!/usr/bin/env python3
"""Expected Ares table for the RSP probe arms S, C and D (EMU contract; CPU only, no console, no Ares run made here).

Why: a probe whose Ares run cannot be checked against a table registered BEFORE the run is not a gate for the console.
The registration in 2026-10-24_rsp_residual_account_and_probe_design_v1.md had PHYS/HEUR predictions only.  This module
adds, per cell, (1) STRUCTURAL counts that must match exactly, derived from the kernel source and the DMEM layout, and
(2) an EMU timing prediction from an Ares-calibrated model.  Labels on every number:

  STRUCT          exact, derived from `benchmarks/n64/kernels/rsp_scaled_i4.S` (DMA call sites, GV_* offsets)
  SIM-ARES        Pipe instruction paths (same tracer as the PHYS model) + Ares-calibrated DMA remainders
                  (`rsp_dma_hide_probe/ares_analysis.json`, 384 samples) + the Ares DMA rule
                  `dmaQueue((length+8)/8*3)` = 1 RSP clk per 8 B line, no start-up latency
                  (ares/n64/rsp/dma.cpp lines 5-8, 21-27 of ares-a776c509bdec in /Volumes/NVM/n64-research)
  HEUR            the two unmeasured knobs of the model: instructions between the chunk-start DMA issue and the first
                  idle poll (20 +/- 6 clk) and the poll granularity of a drained write (16..20 clk)
Nothing here is a physical-console number and Ares DMA timing is not authoritative for silicon.
Run: python3 -m codesign.event_sim.rsp_probe_ares_table_v1 [--json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from . import rsp_residual_account_v1 as R

ROOT = R.ROOT
ARES_ANALYSIS = ROOT / "benchmarks/n64/rsp_dma_hide_probe/ares_analysis.json"
ARES_DMA_RULE_CLK_PER_8B = 1.0          # dma.cpp: (length+8)/8*3 thread-clock units per line, 3 units = 1 RSP clk
TICKS_PER_CLK = 3 / 4                   # Count ticks (46.875 MHz) per RSP clk (62.5 MHz)


def round8(n: int) -> int:
    """SP DMA hardware length rule: ((len-1) & 0xfff | 7) + 1 bytes (mupen64plus-core rsp_core.c:45; ares dma.cpp)."""
    return (n + 7) // 8 * 8


def layout(text: str | None = None) -> dict:
    """GV_* offsets from the kernel and the largest legal group count G per mode (STRUCT)."""
    text = text if text is not None else R.KERNEL.read_text()
    off = {m.group(1): int(m.group(2), 16)
           for m in re.finditer(r"#define (GV_\w+)\s+\(%lo\(GV_STATE\)\+0x([0-9A-Fa-f]+)\)", text)}
    cached = min((off["GV_W0"] - off["GV_ACT"]) // 128,                    # activation cache, 128 B per group
                 (off["GV_CACHE_SUMS"] - off["GV_CACHE_META"]) // 8,       # scale slab, 8 B per group
                 (off["GV_PARAM"] - off["GV_CACHE_SUMS"]) // 4)            # group sums, 4 B per group
    streamed = min((off["GV_SUMS"] - off["GV_M0"]) // 8, (off["GV_W0"] - off["GV_SUMS"]) // 4)
    assert off["GV_ACT"] + 128 <= off["GV_M0"], "streamed activation block overlaps the scale slab"
    m = re.search(r"sltiu\s+a3,\s*t1,\s*(\d+)", text)
    return {"offsets": off, "cached_g_max": cached, "streamed_g_max": streamed,
            "kernel_cached_threshold_lt": int(m.group(1)) if m else None}


def dma_counts(rows: int, cols: int) -> dict:
    """Exact DMA issues and bytes of one ScaledGemv_Batch command (STRUCT).  Blocking = DMAIn, async = DMAInAsync/OutAsync."""
    if rows % 32 or cols % 64:
        raise ValueError("rows must be a multiple of 32 and cols of 64")
    G, chunks = cols // 64, rows // 32
    cached = G <= 8
    k = {"sums_blocking": (1, round8(4 * G))}
    if cached:
        k["act_cache_blocking"] = (1, 128 * G)
    k["weights_1KiB_async"] = (chunks * G, chunks * G * 1024)
    k["scales_2D_async"] = (chunks, chunks * 8 * G)               # one 2D DMA per chunk: G lines of 8 B
    if not cached:
        k["act_stream_128B_blocking"] = (chunks * G, chunks * G * 128)
    k["out_128B_async"] = (chunks, chunks * 128)
    return {"rows": rows, "cols": cols, "G": G, "chunks": chunks, "tiles": chunks * G, "cached": cached,
            "dma": {n: {"issues": i, "bytes": b} for n, (i, b) in k.items()},
            "issues_total": sum(i for i, _ in k.values()), "bytes_total": sum(b for _, b in k.values())}


def ares_model():
    """(remainders, heur-by-level, pipe scale, calibration table).  Remainder = Ares arm delta minus Pipe delta of the same pair."""
    a = json.loads(ARES_ANALYSIS.read_text())
    clk = a["slope_rsp_clk_equiv_per_tile_mean"]
    P = {arm: R.probe_tile_pipe(arm) for arm in R.PROBE_ARMS}
    d = lambda x, y: (clk[x] - clk[y]) - (P[x] - P[y])
    rem = {"issue8": d("pf8", "nodma"), "xfer1k": d("pf", "pf8"), "act_blocking": d("pfact", "pf"),
           "issue128": d("pfhide", "pf"), "out_per8": d("pfout8", "pf")}
    scale = clk["nodma"] / P["nodma"]
    mk = lambda gap, out_t: R.Heur(slope_clk_per_b=(ARES_DMA_RULE_CLK_PER_8B / 8,) * 3, row_2d_clk=(ARES_DMA_RULE_CLK_PER_8B,) * 3,
                                   chunk_gap_clk=gap, out_t_clk=(out_t,) * 3)
    heur = {"lo": mk(26.0, 16.0), "mid": mk(20.0, 18.0), "hi": mk(14.0, 20.0)}     # lo = most hidden, hi = most exposed
    # Validation of the Ares rule on recorded Ares data: the blocking 128 B remainder should be 16 clk + poll granularity.
    check = {"act_blocking_remainder_clk": rem["act_blocking"], "dma_rule_128B_clk": 128 / 8,
             "poll_granularity_clk": rem["act_blocking"] - 128 / 8, "xfer1k_exposure_clk": rem["xfer1k"]}
    return rem, heur, scale, check


def command_ares(rows: int, cols: int, model=None) -> dict:
    """RSP-side Ares prediction for one command, clk (lo/mid/hi), without CPU/rspq command overhead (unknown constant K)."""
    rem, heur, scale, _ = model or ares_model()
    paths = R.kernel_paths()
    out = {}
    for lvl, h in heur.items():
        p = R.predict_command(rows, cols, paths, rem, h, "mid", pipe_scale=scale)
        out[lvl] = p
    pipe_floor = sum(v for v, lab in out["mid"].blocks.values() if lab == "SIM-PIPE")
    return {"clk": {l: round(p.clk, 1) for l, p in out.items()},
            "clk_per_tile": {l: round(p.clk_per_tile, 2) for l, p in out.items()},
            "ticks": {l: round(p.clk * TICKS_PER_CLK, 1) for l, p in out.items()},
            "pipe_floor_clk": round(pipe_floor, 1), "pipe_floor_ticks": round(pipe_floor * TICKS_PER_CLK, 1)}


def _fit(xs, ys):
    return R._fit_line(xs, ys)


def arm_c(model=None) -> dict:
    model = model or ares_model()
    L = layout()
    cells = {}
    for name, Gs, T in (("cached", (1, 2, 4, 8), 256), ("streamed", (9, 12, 16, 21), 1008)):
        pts = []
        for G in Gs:
            rows, cols = 32 * T // G, 64 * G
            assert G <= (L["cached_g_max"] if name == "cached" else L["streamed_g_max"]), "G outside the kernel contract"
            pts.append({"G": G, **dma_counts(rows, cols), "ares": command_ares(rows, cols, model)})
        slope = {}
        for lvl in ("lo", "mid", "hi"):
            c, base = _fit([p["chunks"] for p in pts], [p["ares"]["clk"][lvl] for p in pts])
            slope[lvl] = {"chunk_cost_clk": round(c, 1), "per_group_cost_clk": round(base / T, 2)}
        cells[name] = {"T": T, "points": pts, "fit": slope}
    cells["streamed_minus_cached_per_group_clk"] = {
        l: round(cells["streamed"]["fit"][l]["per_group_cost_clk"] - cells["cached"]["fit"][l]["per_group_cost_clk"], 2)
        for l in ("lo", "mid", "hi")}
    return cells


def arm_d(model=None) -> dict:
    rem, heur, scale, _ = model or ares_model()
    a = json.loads(ARES_ANALYSIS.read_text())["arm_minus_nodma"]["pf8"]["mean_rsp_clk"]
    xfer = lambda n, h: R.transfer_clk(n, rem["act_blocking"], h, "mid")
    cells = {"D1_blocking_1KiB_read": {l: round(a + xfer(1024, h), 1) for l, h in heur.items()},
             "D2a_blocking_2D_scale_8_rows": {l: round(8 * h.row_2d_clk[1], 1) for l, h in heur.items()},
             "D2b_blocking_2D_scale_21_rows": {l: round(21 * h.row_2d_clk[1], 1) for l, h in heur.items()},
             "D3_blocking_128B_write": {l: round(h.out_t_clk[1] - h.out_gap_clk, 1) for l, h in heur.items()}}
    structure = {"D1": {"issues": 1, "bytes": 1024}, "D2a": {"issues": 1, "bytes": 64, "lines": 8},
                 "D2b": {"issues": 1, "bytes": 168, "lines": 21}, "D3": {"issues": 1, "bytes": 128}}
    return {"exposed_clk_vs_nodma_tile": cells, "structure": structure,
            "note": "D1 = Ares pf8 issue-path delta + blocking 1 KiB wait (same formula as the PHYS prediction, Ares terms)"}


def arm_s(model=None) -> dict:
    """SOL5 stage shapes (ffn 960): Ares RSP-only per-command mix, tile-weighted.  The stage rate itself comes from the Ares run."""
    model = model or ares_model()
    shapes = dict(R.decoder_shapes(960), head=R.HEAD_SHAPE)
    per = {n: command_ares(r, c, model) for n, (r, c) in shapes.items()}
    tiles = {n: (r // 32) * (c // 64) for n, (r, c) in shapes.items()}
    mix = {l: round(sum(tiles[n] * per[n]["clk_per_tile"][l] for n in tiles) / sum(tiles.values()), 1) for l in ("lo", "mid", "hi")}
    return {"shapes": {n: {"rows": r, "cols": c, "tiles": tiles[n]} for n, (r, c) in shapes.items()},
            "ares_rsp_only_mix_clk_per_tile": mix,
            "rule": ("Let m = Ares sum(per-command submit-to-end ticks)/sum(tiles) in clk (x4/3) and s = Ares stage rate from the same run. "
                     "o = s - m is the Ares outside-command time.  o >= 40 clk/tile: the PHYS scope gap (76) is reproduced by software/harness work "
                     "in the emulator, so it is not a silicon effect.  o <= 15: Ares does not reproduce it, so silicon interference (RDRAM/PI/CPU "
                     "contention) is the remaining candidate.  15..40: split.  m itself should land in mix + K, with K the Ares command overhead "
                     "measured from the fixed-size empty command of arm C (same session)."),
            "structural": "stage commands and tiles come from the SOL5 harness command table; sum(tiles of stamped commands) must equal the stage tile count exactly"}


def build() -> dict:
    model = ares_model()
    rem, _, scale, check = model
    return {"label": "STRUCT + SIM-ARES + HEUR; written before any Ares or console run of arms S/C/D",
            "ares_definition": {
                "count": ("An Ares count is a number the ROM prints from inside the emulator run (emulator_or_console=runtime, scope=cpu-count-wall "
                          "or a structural counter line), never a physical timing.  Timing counts are CP0 Count ticks (46.875 MHz) between "
                          "RSP_SUBMIT and RSP_WAIT_END of one command, median of the trials; clk = ticks x 4/3."),
                "structural_counters": ("per command shape: tiles, chunks, G, and DMA issues/bytes by kind from an Ares-only counting build "
                                        "(DMEM counters bumped at each DMA call site; the production and PHYS ROMs are built without them) plus the "
                                        "host-oracle output hash, DMEM canary check and sums/scale/weight read-back (as in the dma-hide probe)"),
                "gates": ["oracle hash equal for every cell", "structural counters equal the STRUCT table exactly",
                          "timing cells inside the SIM-ARES lo..hi band, else report as a finding about the Ares model, not a failure of the ROM",
                          "fit quantities (chunk cost c, per-group cost a) are compared as differences between G cells, which cancel the unknown "
                          "Ares command overhead K"]},
            "layout": layout(), "ares_calibration": {"remainders_clk": {k: round(v, 3) for k, v in rem.items()},
                                                       "pipe_scale": round(scale, 5), "rule_check": {k: round(v, 3) for k, v in check.items()}},
            "arm_C": arm_c(model), "arm_D": arm_d(model), "arm_S": arm_s(model),
            "not_covered": "arms T and P (RDRAM traffic and placement): Ares has no RDRAM contention model for them; no Ares table is registered"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    r = build()
    if "--json" in argv:
        print(json.dumps(r, indent=1))
        return 0
    L = r["layout"]
    print("LAYOUT (STRUCT): cached G <= %d (kernel sltiu < %s), streamed G <= %d" % (L["cached_g_max"], L["kernel_cached_threshold_lt"], L["streamed_g_max"]))
    c = r["ares_calibration"]
    print("ARES CALIBRATION (SIM-ARES): remainders", c["remainders_clk"], "pipe scale", c["pipe_scale"], "rule check", c["rule_check"])
    for name in ("cached", "streamed"):
        cell = r["arm_C"][name]
        print("ARM C %s, T=%d" % (name, cell["T"]))
        for p in cell["points"]:
            print("  G=%-2d %5dx%-5d chunks=%-4d DMA issues=%-5d bytes=%-8d  RSP-only clk lo/mid/hi %s/%s/%s  ticks(mid)=%s  Pipe floor %s clk" % (
                p["G"], p["rows"], p["cols"], p["chunks"], p["issues_total"], p["bytes_total"], p["ares"]["clk"]["lo"], p["ares"]["clk"]["mid"],
                p["ares"]["clk"]["hi"], p["ares"]["ticks"]["mid"], p["ares"]["pipe_floor_clk"]))
        print("  fit (lo/mid/hi):", {l: (v["chunk_cost_clk"], v["per_group_cost_clk"]) for l, v in cell["fit"].items()})
    print("ARM C streamed minus cached per group:", r["arm_C"]["streamed_minus_cached_per_group_clk"])
    print("ARM D exposed clk:", json.dumps(r["arm_D"]["exposed_clk_vs_nodma_tile"]))
    print("ARM S Ares RSP-only mix clk/tile:", r["arm_S"]["ares_rsp_only_mix_clk_per_tile"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
