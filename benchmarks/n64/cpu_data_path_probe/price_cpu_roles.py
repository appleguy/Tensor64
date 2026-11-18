#!/usr/bin/env python3
"""Price candidate VR4300 roles per token against Tick (Monad, ctx 64, W4 g32 RSP).

Every rate carries its evidence label. Default rates are the best numbers that
exist on 2026-11-17: MEASURED-PHYS anchors where a console capture exists, the
cpu_data_path_probe Ares run (EMU) where it does not. Pass --phys analysis.json
(from run_physical.py) to replace the probe-row rates with console medians; the
labels then read MEASURED-PHYS. Output: markdown table, ranked by the high (conservative) end of
each Tick price range.

    python3 price_cpu_roles.py [--emu ares_analysis.json] [--phys aggregate.json] [--cond solo|pi|pisp] [--json out.json]

--cond picks the physical cells the CPU rates and SP DMA rates come from: solo (nothing
else running), pi (+PI DMA), pisp (+PI+SP DMA, the production case). It needs --phys for
pi/pisp; without --phys the table uses the older fixed anchors and says so.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPU_HZ = 93.75e6

# Tick baseline: codesign/event_sim/results/tick_quant_format_per_token_v1.json (PleIAs/Monad, w4_g32_rsp)
TICK = {
    "token_ms": 3486.302939067734, "pi_ms": 1636.0453177344002, "rsp_ms": 518.826932293406,
    "sp_dma_ms": 506.257807609756, "attention_ms": 1850.2576213333334,
    "pi_bytes_w4": 31_850_496, "q15_bytes": 113_246_208, "weights": 56_623_104,
    # checkpoint_tick.predict(Monad, 64) attention events, SIM-TICK, FP16 KV
    "attn_dots_ms": 239.88226133333333, "attn_softmax_ms": 46.345984, "attn_reduce_ms": 1108.8139093333334,
}
# Monad geometry (codesign/event_sim/checkpoint_geometries.json): 64 layers, 4 heads, head_dim 64, hidden 256, ffn 768
LAYERS, HEADS, HEAD_DIM, HIDDEN, FFN, CTX = 64, 4, 64, 256, 768, 64
ATTN_MACS = 2 * LAYERS * HEADS * CTX * HEAD_DIM          # Q.K and P.V
SCORES = LAYERS * HEADS * CTX
KV_INT8_BYTES = 2 * LAYERS * HEADS * CTX * HEAD_DIM      # K and V, 1 B/elem
KV_APPEND_INT8 = 2 * LAYERS * HEADS * HEAD_DIM           # new K,V row per token
ACT_IN_BYTES = LAYERS * (3 * HIDDEN * 2 + FFN * 2)       # QKV, O, gate/up inputs + down input, Q15
GROUPS = TICK["weights"] // 32

# name: (MB/s, label, source)
RATES = {
    "pi": (19.468, "MEASURED-PHYS", "2026-11-10_pi_timing_v2_physical_results.md fast fit"),
    "sp_dma_2k": (65.6, "MEASURED-PHYS", "rev4 SP DMA 2 KiB (2026-10-19 ceiling note)"),
    "sp_dma_512": (19.6, "MEASURED-PHYS", "rev4 SP DMA 512 B effective service"),
    "sp_dma_out_2k": (67.7, "MEASURED-PHYS", "rev4 SP DMA DMEM->RDRAM 2 KiB"),
    "read": (34.7, "MEASURED-PHYS", "probe-rom2-v4 cold cached line fill (one word per 16 B line)"),
    "write_cde": (None, "EMU", "cpu_data_path_probe cde_sd"),
    "write_alloc": (None, "EMU", "cpu_data_path_probe sd_alloc"),
    "dmem_write": (None, "EMU", "cpu_data_path_probe dmem_sw"),
    "dmem_read": (None, "EMU", "cpu_data_path_probe dmem_lw"),
    "cart_read": (None, "EMU", "cpu_data_path_probe cart_lw"),
}
PROBE_ROW = {"read": "ld_line", "write_cde": "cde_sd", "write_alloc": "sd_alloc",
             "dmem_write": "dmem_sw", "dmem_read": "dmem_lw", "cart_read": "cart_lw"}
MAC_RATES = {"scalar_c_measured": (4.3e6, "MEASURED-PHYS", "probe-rom2 scalar C INT8 GEMV"),
             "optimized_analytic": (13e6, "ANALYTIC", "frozen plan 13 [8,20] MMAC/s")}
CONTENTION_PI = (1.0105, "MEASURED-PHYS", "probe-rom2 cache stream under PI, median")
COND_NAME = {"solo": "solo", "pi": "+PI", "pisp": "+PI+SP"}
# rows the probe marks expected-invalid under SP/PI DMA (CPU DMEM / cart reads); their solo cell is the rate, used only between DMAs
ALWAYS_SOLO = ("dmem_write", "dmem_read", "cart_read")
# SP DMA physical window rows: (aggregate cond, row) per probe condition. idle = CPU not streaming.
SP_ROWS = {"solo": ("sp", "idle"), "pi": ("pisp", "idle"), "pisp": ("pisp", "ld_line")}


def load_rates(emu: Path | None, phys: Path | None, cond: str = "solo") -> dict:
    """Return {key: (MB/s, label, source)}. cond selects the aggregate cells (solo|pi|pisp)."""
    rates = dict(RATES)
    if emu:
        table = json.loads(emu.read_text())["table"]
        solo = {e["row"]: e for e in table if e["cond"] == "solo"}
        for key, row in PROBE_ROW.items():
            if row in solo and solo[row]["mbps_median"] is not None and rates[key][1] != "MEASURED-PHYS":  # emulator never replaces a console anchor
                rates[key] = (solo[row]["mbps_median"], "EMU", f"cpu_data_path_probe {row} solo ({emu.name})")
    if phys:
        table = json.loads(phys.read_text())["table"]
        cell = {(e["cond"], e["row"]): e for e in table}
        for key, row in PROBE_ROW.items():
            c = "solo" if key in ALWAYS_SOLO else cond
            e = cell.get((c, row))
            if e is None or e["mbps_median"] is None or e.get("expected_invalid"):
                continue
            rates[key] = (e["mbps_median"], "MEASURED-PHYS", f"cpu_data_path_probe {row} {c} ({phys.name})")
        sp_cond, sp_row = SP_ROWS[cond]
        e = cell.get((sp_cond, sp_row))
        if e is None or e["sp_window_mbps_median"] is None:
            raise SystemExit(f"{phys}: no SP DMA window rate for cond={sp_cond} row={sp_row}")
        src = f"cpu_data_path_probe SP DMA window, {sp_row} row, cond {sp_cond} ({phys.name}); 2 KiB RDRAM->DMEM only"
        rates["sp_dma_2k"] = (e["sp_window_mbps_median"], "MEASURED-PHYS", src)
        rates["sp_dma_512"] = (e["sp_window_mbps_median"], "MEASURED-PHYS", src + "; 512 B not measured, 2 KiB rate used")
        rates["sp_dma_out_2k"] = (e["sp_window_mbps_median"], "MEASURED-PHYS", src + "; DMEM->RDRAM not measured, RDRAM->DMEM rate used")
    return rates


def ms(nbytes: float, mbps: float) -> float:
    return nbytes / (mbps * 1e6) * 1e3


def roles(r: dict, pi_factor: float, cond_label: str) -> list[dict]:
    """pi_factor multiplies the read rate only when r holds uncontended anchors (no --phys); with --phys the cells are already contended."""
    rd, wc, dw, dr, cr = (r[k][0] for k in ("read", "write_cde", "dmem_write", "dmem_read", "cart_read"))
    mac_lo, mac_hi = MAC_RATES["scalar_c_measured"][0], MAC_RATES["optimized_analytic"][0]
    out = []
    # 1. attention dots+reduce over INT8 KV on CPU vs Tick (INT8 KV halves reduce)
    tick_int8 = TICK["attn_dots_ms"] + TICK["attn_reduce_ms"] * 0.5
    kv_ms = ms(KV_INT8_BYTES, rd) * pi_factor
    cpu_hi = kv_ms + ATTN_MACS / mac_lo * 1e3
    cpu_lo = kv_ms + ATTN_MACS / mac_hi * 1e3
    out.append({"role": "Attention Q.K and P.V over INT8 KV (2 MiB/token) on CPU",
                "cpu_ms": (cpu_lo, cpu_hi), "price_ms": (cpu_lo - tick_int8, cpu_hi - tick_int8),
                "basis": f"KV read {kv_ms:.0f} ms at read rate {rd:.2f} MB/s ({cond_label}) x {pi_factor:.4f} extra PI factor; {ATTN_MACS/1e6:.2f} M MAC at 13 (ANALYTIC) .. 4.3 (MEASURED-PHYS) MMAC/s; vs Tick INT8-KV dots+reduce {tick_int8:.0f} ms (SIM-TICK)",
                "uses": ["read"]})
    # 2. softmax stays on CPU; data path choice only
    sm_in = SCORES * 4
    via_dmem = ms(sm_in, dr) + ms(sm_in, dw)
    sp_in = ms(sm_in, r["sp_dma_2k"][0])
    via_rdram = sp_in + ms(sm_in, rd) + ms(sm_in, dw)
    out.append({"role": "Softmax (16,384 scores/token) on CPU",
                "cpu_ms": (TICK["attn_softmax_ms"] + min(via_dmem, via_rdram), TICK["attn_softmax_ms"] + max(via_dmem, via_rdram)),
                "price_ms": (-TICK["attn_softmax_ms"], 0.0),
                "basis": f"compute = Tick softmax {TICK['attn_softmax_ms']:.1f} ms (SIM-TICK); scores in by CPU LW from DMEM {ms(sm_in, dr):.1f} ms vs SP DMA {sp_in:.1f} ms + cached read {ms(sm_in, rd):.1f} ms; out by CPU SW to DMEM {ms(sm_in, dw):.1f} ms; price 0 serial, -{TICK['attn_softmax_ms']:.0f} if hidden under the PI stream",
                "uses": ["dmem_read", "dmem_write", "read"]})
    # 3. CPU feeds small activation vectors straight into DMEM instead of SP DMA
    RATES_SP512 = r["sp_dma_512"]
    dma = ms(ACT_IN_BYTES, RATES_SP512[0])
    cpu = ms(ACT_IN_BYTES, dw)
    out.append({"role": "Activation vectors into DMEM by CPU SW (instead of 512 B SP DMAs)",
                "cpu_ms": (cpu, cpu), "price_ms": (cpu - dma, cpu - dma),
                "basis": f"{ACT_IN_BYTES/1024:.0f} KiB/token: CPU SW {cpu:.1f} ms at {dw:.2f} MB/s vs SP DMA {dma:.1f} ms at {RATES_SP512[0]:.2f} MB/s ({RATES_SP512[1]}); {'CPU SW is faster' if cpu < dma else 'SP DMA is faster'} by {abs(cpu - dma):.1f} ms; results stay on SP DMA out (CPU DMEM reads are slow)",
                "uses": ["dmem_write"]})
    # 4. KV append (quantize new K,V row to INT8 and store with CDE)
    q = ms(KV_APPEND_INT8 * 2, 7.0)
    w = ms(KV_APPEND_INT8, wc)
    out.append({"role": "KV append: quantize new K,V to INT8, CDE store (32 KiB/token)",
                "cpu_ms": (q + w, q + w), "price_ms": (q + w, q + w),
                "basis": f"convert {q:.1f} ms at 7 MB/s (MEASURED-PHYS activation conversion) + store {w:.2f} ms at CDE rate; required work, small",
                "uses": ["write_cde"]})
    # 5. group-scale epilogue moved from RSP to CPU
    sums = GROUPS * 4
    cpu = ms(sums + GROUPS * 2, rd) + GROUPS * 10 / CPU_HZ * 1e3
    extra_dma = ms(sums, r["sp_dma_out_2k"][0])
    rsp_saved = (0.5727 - 0.518) * TICK["weights"] / 62.5e6 * 1e3
    out.append({"role": "Apply W4 g32 group scales on CPU (RSP emits per-group partial sums)",
                "cpu_ms": (cpu, cpu), "price_ms": (0.0, cpu + extra_dma),
                "basis": f"{GROUPS/1e6:.2f} M groups: read sums+scales {ms(sums + GROUPS * 2, rd):.0f} ms + 10 cyc/group (ANALYTIC) + {extra_dma:.0f} ms extra SP DMA out; saves {rsp_saved:.0f} ms of RSP time; RSP {TICK['rsp_ms']:.0f} ms is {'already hidden under' if TICK['rsp_ms'] < TICK['pi_ms'] else 'not hidden under'} PI {TICK['pi_ms']:.0f} ms (SIM-TICK)",
                "uses": ["read"]})
    # 6. entropy-decode the weight stream (assume 20% fewer PI bytes, 10 cyc/symbol)
    comp = TICK["pi_bytes_w4"] * 0.8
    move = ms(comp, rd) + ms(TICK["pi_bytes_w4"], wc)
    alu = TICK["weights"] * 10 / CPU_HZ * 1e3
    pi_new = TICK["pi_ms"] * 0.8
    full = max(pi_new, move + alu) - TICK["pi_ms"]
    t_full = move + alu
    f = TICK["pi_ms"] / (t_full + TICK["pi_ms"] * 0.2)
    best_partial = TICK["pi_ms"] * (1 - 0.2 * f) - TICK["pi_ms"]
    out.append({"role": "Entropy-decode a compressed weight stream (fewer PI bytes)",
                "cpu_ms": (move, t_full), "price_ms": (best_partial, full),
                "basis": f"assumes 20% fewer cart bytes (PI {TICK['pi_ms']:.0f} -> {pi_new:.0f} ms, UNMEASURED) and 10 cyc/symbol (ANALYTIC); data movement alone {move:.0f} ms (read compressed + CDE write W4) {'exceeds' if move > pi_new else 'does not exceed'} the new PI time {pi_new:.0f} ms (computed at {cond_label} rates); best split decodes {f*100:.0f}% of the stream",
                "uses": ["read", "write_cde"]})
    # 7. LUT / codebook dequant W4 -> Q15 in RDRAM for the RSP W16 kernel
    move = ms(TICK["pi_bytes_w4"], rd) + ms(TICK["q15_bytes"], wc)
    alu = TICK["weights"] * 4 / CPU_HZ * 1e3
    tick_cpu = 11893.172459016392
    tok = max(TICK["pi_ms"], 1800.0277603902439, move + alu) + TICK["attention_ms"]
    out.append({"role": "LUT / group-scale dequant W4 -> Q15 in RDRAM (RSP W16 kernel)",
                "cpu_ms": (move + alu, move + alu), "price_ms": (tok - TICK["token_ms"], tok - TICK["token_ms"]),
                "basis": f"read W4 {ms(TICK['pi_bytes_w4'], rd):.0f} ms + CDE write Q15 {ms(TICK['q15_bytes'], wc):.0f} ms + 4 cyc/weight LUT {alu:.0f} ms (ANALYTIC); Tick's 12.2 MB/s RMW figure gave CPU {tick_cpu:.0f} ms",
                "uses": ["read", "write_cde"]})
    # 8. CPU reads straight from cart space instead of PI DMA
    be = 1.237e-6 * cr * 1e6
    out.append({"role": "CPU LW straight from cart space instead of PI DMA",
                "cpu_ms": (None, None), "price_ms": (None, None),
                "basis": f"cart LW {cr:.2f} MB/s vs PI DMA 19.47 MB/s + 1.237 us intercept (MEASURED-PHYS): direct reads only win below ~{be:.1f} B; not a role",
                "uses": ["cart_read"]})
    return out


def fmt(v):
    lo, hi = v
    if lo is None:
        return "n/a"
    if abs(hi - lo) < 0.05:
        return f"{lo:+.1f}"
    return f"{lo:+.0f} .. {hi:+.0f}"


def render(rs: list[dict], rates: dict) -> str:
    # Rank by the conservative (high) end of each price range; n/a last.
    ranked = sorted(rs, key=lambda x: (x["price_ms"][1] is None, x["price_ms"][1] if x["price_ms"][1] is not None else 0))
    lines = ["| rank | CPU role | CPU ms/token | Tick price, ms/token vs 3486 | rate labels used | basis |", "|---:|---|---:|---:|---|---|"]
    for i, x in enumerate(ranked, 1):
        c = x["cpu_ms"]
        cpu = "n/a" if c[0] is None else (f"{c[0]:.0f}" if abs(c[1] - c[0]) < 0.5 else f"{c[0]:.0f} .. {c[1]:.0f}")
        labels = ", ".join(f"{u}={rates[u][0]:.2f} {rates[u][1]}" for u in x["uses"])
        lines.append(f"| {i} | {x['role']} | {cpu} | {fmt(x['price_ms'])} | {labels} | {x['basis']} |")
    lines += ["", "| rate | MB/s | label | source |", "|---|---:|---|---|"]
    for k, (v, lab, src) in rates.items():
        lines.append(f"| {k} | {v:.2f} | {lab} | {src} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emu", type=Path, default=HERE / "ares_analysis.json")
    ap.add_argument("--phys", type=Path, help="aggregate.json from run_physical.py")
    ap.add_argument("--cond", choices=sorted(COND_NAME), default="solo", help="physical cells to price with (default solo)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    if a.cond != "solo" and not a.phys:
        raise SystemExit(f"--cond {a.cond} needs --phys aggregate.json")
    rates = load_rates(a.emu if a.emu and a.emu.is_file() else None, a.phys, a.cond)
    missing = [k for k, v in rates.items() if v[0] is None]
    if missing:
        raise SystemExit(f"no rate for {missing}: pass --emu ares_analysis.json or --phys analysis.json")
    pi_factor = 1.0 if a.phys else CONTENTION_PI[0]
    cond_label = COND_NAME[a.cond] if a.phys else "fixed anchors, no --phys"
    rs = roles(rates, pi_factor, cond_label)
    if a.json:
        a.json.write_text(json.dumps({"cond": a.cond if a.phys else None, "rates": rates, "roles": rs}, indent=2) + "\n")
    print(f"Condition: {cond_label}; SP DMA rates: {rates['sp_dma_2k'][2]}\n")
    print(render(rs, rates))


if __name__ == "__main__":
    main()
