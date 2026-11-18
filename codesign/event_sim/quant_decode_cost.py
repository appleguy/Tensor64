"""Per-token weight traffic and decode work for candidate N64 quantization formats (b-xa92f.1).

Labels: FLOOR = PI transfer lower bound at the MEASURED-PHYS ticks/byte rate
(checkpoint_tick.CURRENT_PI_TICKS_PER_BYTE); DECODE-WORK = unpriced element/scale/LUT
counts, since no decode unit cost is measured for these formats (SIM-TICK pricing needs a
console probe). required_decode_mw_per_s is the decode rate that keeps the token PI-bound.
"""
from __future__ import annotations

import json
import sys
from typing import Any

from codesign.event_sim import checkpoint_tick as ct

# (name, weight bits, scale bytes per scale, scale granularity, codebook bytes per matrix)
RSP_MHZ = 62.5  # RSP clock; cycles/MAC -> MMAC/s = RSP_MHZ / cycles
# RSP cycles/MAC anchors. 0.518 = 62.5 MHz / 120.662 MMAC/s (MEASURED-PHYS, promoted INT4 ScaledGemv_Batch);
# others are ANALYTIC from docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md (frozen medians; epilogue
# 0.0547 cycles/MAC per 64-input group scales with group count). INT3 has no source: 0.60 is an assumption (2-bit plane 0.431 + 1-bit plane).
ANCHOR_CYCLES = RSP_MHZ / 120.662
FORMATS: dict[str, dict[str, Any]] = {
    "int4_8x64_tile_anchor": {"cycles": ANCHOR_CYCLES, "cycles_label": "MEASURED-PHYS", "bits": 4, "scale_bytes": 1, "group": 256, "lut": 0, "note": "existing floor: INT4 + 1 scale byte/256"},
    "int8_per_channel": {"cycles": 0.962, "cycles_label": "ANALYTIC", "bits": 8, "scale_bytes": 2, "group": "row", "lut": 0, "note": "fp16 scale per output row"},
    "int4_group32": {"cycles": ANCHOR_CYCLES + 0.0547, "cycles_label": "ANALYTIC", "bits": 4, "scale_bytes": 2, "group": 32, "lut": 0, "note": "fp16 scale per 32 weights"},
    "int4_group64": {"cycles": ANCHOR_CYCLES, "cycles_label": "MEASURED-PHYS (kernel is 64-input groups)", "bits": 4, "scale_bytes": 2, "group": 64, "lut": 0, "note": "fp16 scale per 64 weights"},
    "int4_group128": {"cycles": ANCHOR_CYCLES - 0.0273, "cycles_label": "ANALYTIC", "bits": 4, "scale_bytes": 2, "group": 128, "lut": 0, "note": "fp16 scale per 128 weights"},
    "int3_group64": {"cycles": 0.60, "cycles_label": "ANALYTIC (assumption, no source)", "bits": 3, "scale_bytes": 2, "group": 64, "lut": 0, "note": "3-bit planes, fp16 scale per 64"},
    "ternary_5trit_row": {"cycles": 1.136, "cycles_label": "ANALYTIC (frozen, Ares K=40 only)", "bits": 1.6, "scale_bytes": 2, "group": "row", "lut": 0, "note": "5 trits/byte, fp16 row scale"},
    "ternary_2bit_row": {"cycles": 0.735, "cycles_label": "ANALYTIC (frozen)", "bits": 2, "scale_bytes": 2, "group": "row", "lut": 0, "note": "2 bits/weight, fp16 row scale"},
    "codebook16_row_scale": {"cycles": None, "cycles_label": "UNPRICED (RSP has no vector gather)", "bits": 4, "scale_bytes": 2, "group": "row", "lut": 16 * 2, "note": "16-entry fp16 codebook per matrix, fp16 row scale"},
    "codebook256_row_scale": {"cycles": None, "cycles_label": "UNPRICED (RSP has no vector gather)", "bits": 8, "scale_bytes": 2, "group": "row", "lut": 256 * 2, "note": "256-entry fp16 codebook per matrix, fp16 row scale"},
}


def matrices(g: ct.Geometry) -> list[tuple[str, int, int, int]]:
    """Streamed matrices as (name, out_dim, in_dim, count) from the pinned geometry shapes.

    Falcon-H1 Mamba2 in_proj is hidden -> 2*d_ssm + 2*n_groups*d_state + n_heads (768,24 heads,
    d_state 64 -> 1688 rows) and out_proj is d_ssm -> hidden. The output head is streamed; the
    input embedding is a one-row gather and is not.
    """
    rows: list[tuple[str, int, int, int]] = []
    layers = g.num_hidden_layers
    for name, (out, inp) in {**g.attention_shapes, **g.mlp_shapes}.items():
        rows.append((name, out, inp, layers))
    if g.model_type == "falcon_h1":
        in_rows = 2 * g.mamba_d_ssm + 2 * g.mamba_n_groups * g.mamba_d_state + g.mamba_n_heads
        rows.append(("mamba_in_proj", in_rows, g.hidden_size, layers))
        rows.append(("mamba_out_proj", g.hidden_size, g.mamba_d_ssm, layers))
    rows.append(("output_head", *g.output_head_shape, 1))
    return rows


def _read_params(g: ct.Geometry) -> int:
    """Parameters streamed per token: all weights, minus an untied embedding (one-row gather).

    Geometry num_parameters based; kept for the tied/untied accounting check. price() uses
    matrix_params(), which is exact from the shapes.
    """
    embedding = g.embedding_shape[0] * g.embedding_shape[1]
    return g.num_parameters if g.tie_word_embeddings else g.num_parameters - embedding


def matrix_params(g: ct.Geometry) -> int:
    return sum(o * i * n for _, o, i, n in matrices(g))


def _matrix_count(g: ct.Geometry) -> int:
    return sum(n for *_, n in matrices(g))


def _scale_count(g: ct.Geometry, group: Any) -> int:
    """Scales per matrix row: one per output row, or ceil(in/group) per row."""
    return sum((o if group == "row" else o * -(-i // group)) * n for _, o, i, n in matrices(g))


def weight_bytes(g: ct.Geometry, fmt: str) -> int:
    spec = FORMATS[fmt]
    packed = sum(-(-o * i * spec["bits"] // 8) * n for _, o, i, n in matrices(g))
    return int(packed + _scale_count(g, spec["group"]) * spec["scale_bytes"] + spec["lut"] * _matrix_count(g))


def price(g: ct.Geometry, fmt: str) -> dict[str, Any]:
    spec = FORMATS[fmt]
    params = matrix_params(g)
    scales = _scale_count(g, spec["group"])
    total = weight_bytes(g, fmt)
    pi_ms = total * ct.CURRENT_PI_TICKS_PER_BYTE / ct.TICKS_PER_MS
    cycles = spec["cycles"]
    rsp_ms = None if cycles is None else round(params * cycles / (RSP_MHZ * 1e3), 2)
    return {
        "rsp_cycles_per_mac": None if cycles is None else round(cycles, 4), "rsp_cycles_label": spec["cycles_label"],
        "decode_compute_ms": rsp_ms, "decode_compute_label": "SIM-TICK (cycles x MACs; GEMV batch 1)",
        "token_ms_overlap": None if rsp_ms is None else round(max(pi_ms, rsp_ms), 2),
        "token_ms_serial": None if rsp_ms is None else round(pi_ms + rsp_ms, 2),
        "format": fmt, "note": spec["note"], "bits_per_weight": round(total * 8 / params, 4),
        "bytes_per_token": total, "pi_floor_ms": round(pi_ms, 2), "label": "FLOOR",
        "decode_work": {"elements": params, "scale_loads": scales, "lut_lookups": params if spec["lut"] else 0,
                        "label": "DECODE-WORK (unpriced; needs RSP/CPU probe)"},
        "required_decode_melem_per_s": round(params / (pi_ms / 1000) / 1e6, 2),
    }


# ---- b-nw4x0: four RSP-native kernel models (W8 LPV/LUV, W16 Q15, W4 g32 RSP unpack, W4 CPU dequant) ----
# Ledger terms are cycles/MAC from the 2026-10-19 promoted-INT4 accounting (MEASURED-PHYS total 0.518; named terms ANALYTIC).
# SP DMA anchors: cpu_data_path_probe corrected ROM, console, 3 repeats (Tensor64-Private/results/20261117T222206Z-cpu-data-path-probe-corrected/aggregate.json),
# SP DMA window rate, 2 KiB RDRAM->DMEM back-to-back, median. Table in docs/research_notes/2026-11-17_cpu_data_path_probe.md (DMA-side rates).
SP_DMA_BYTES_PER_S = 365.53e6      # MEASURED-PHYS idle row, SP DMA alone, CPU idle. Replaces rev4 65.6e6, a blocking per-DMA wait figure (see note)
SP_DMA_PI_SLOWDOWN = 365.53 / 338.91   # MEASURED-PHYS idle row, SP DMA alone / SP DMA with PI DMA streaming (338.91 MB/s) = 1.0785; was U08 1.0427
SP_DMA_CPU_STREAM_FACTOR = 338.91 / 152.10   # MEASURED-PHYS +PI+SP idle row / ld_line row (CPU cached-read stream during PI+SP) = 2.228; applies only when the CPU streams RDRAM (w4_cpu_dequant)
SP_DMA_REV4_BYTES_PER_S = 65.6e6   # RETIRED rev4 2 KiB figure (65.4-65.8): ~24.6 us fixed issue+wait per DMA + 2 KiB at ~365 MB/s; kept only for old-vs-new comparisons
CPU_DEQUANT_BYTES_PER_S = 12.2e6   # MEASURED-PHYS CPU_AFFINE_EPILOGUE (best measured CPU read/modify/write rate); optimistic
CPU_DEQUANT_BYTES_PER_S_LOW = 7.0e6   # MEASURED-PHYS CPU_ACTIVATION_QUANTIZATION; pessimistic
T_UNPACK, T_DOT, T_LOAD_VEC, T_REDUCE, T_EPI64, T_RESIDUAL = 0.1875, 0.125, 0.125, 0.0234, 0.0547, 0.084
WEIGHT_FORMATS = ("w8_row_lpv", "w16_q15", "w4_g32_rsp", "w4_cpu_dequant")
FORMATS.update({
    "w8_row_lpv": {"cycles": None, "cycles_label": "EXTRAPOLATED (kernel_breakdown)", "bits": 8, "scale_bytes": 2, "group": "row", "lut": 0, "note": "W8 per-row scale, LPV/LUV bytes straight into 16-bit lanes"},
    "w16_q15": {"cycles": None, "cycles_label": "EXTRAPOLATED (kernel_breakdown)", "bits": 16, "scale_bytes": 0, "group": "row", "lut": 0, "note": "W16 Q15, LQV"},
    "w4_g32_rsp": {"cycles": None, "cycles_label": "EXTRAPOLATED (kernel_breakdown)", "bits": 4, "scale_bytes": 2, "group": 32, "lut": 0, "note": "W4 g32 fp16 scale, RSP shift/mask unpack"},
    "w4_cpu_dequant": {"cycles": None, "cycles_label": "EXTRAPOLATED (kernel_breakdown)", "bits": 4, "scale_bytes": 2, "group": 32, "lut": 0, "note": "W4 g32 over PI, VR4300 dequants to Q15 in RDRAM, RSP runs W16 kernel"},
})


def rsp_cycles_per_mac(fmt: str, in_dim: int = 256) -> tuple[float, str]:
    """RSP cycles/MAC for a kernel model; serialized ledger (no dual-issue credit) so it is an upper estimate of the ledger."""
    if fmt in ("w8_row_lpv", "w16_q15", "w4_cpu_dequant"):
        # no unpack; one 8-lane load per vector MAC (LPV/LUV/LQV); per-row epilogue amortised over in_dim not 64
        return T_DOT + T_LOAD_VEC + T_REDUCE + T_EPI64 * 64 / in_dim + T_RESIDUAL, "EXTRAPOLATED"
    if fmt == "w4_g32_rsp":
        return ANCHOR_CYCLES + T_EPI64, "EXTRAPOLATED (anchor MEASURED-PHYS 0.518 + g32 epilogue, unpack already in anchor)"
    raise ValueError(fmt)


def kernel_breakdown(g: ct.Geometry, fmt: str) -> dict[str, Any]:
    """Per-token weight-streaming resources in ms: RSP compute, PI, SP DMA, CPU. Resources run concurrently (overlap) or serial."""
    if fmt not in WEIGHT_FORMATS:
        raise ValueError(f"unknown kernel format {fmt}")
    params = matrix_params(g)
    rsp_cycles = sum(o * i * n * rsp_cycles_per_mac(fmt, i)[0] for _, o, i, n in matrices(g))
    rsp_ms = rsp_cycles / (RSP_MHZ * 1e3)
    pi_bytes = weight_bytes(g, fmt)  # cartridge bytes: W4 for cpu_dequant too
    pi_ms = pi_bytes * ct.CURRENT_PI_TICKS_PER_BYTE / ct.TICKS_PER_MS
    cpu_ms = cpu_ms_low = 0.0
    if fmt == "w4_cpu_dequant":
        dmem_bytes = params * 2 + _scale_count(g, 32) * 0  # Q15 weights fed to RSP
        cpu_touch = pi_bytes + params * 2  # read packed+scales, write Q15
        cpu_ms, cpu_ms_low = (cpu_touch / r * 1e3 for r in (CPU_DEQUANT_BYTES_PER_S, CPU_DEQUANT_BYTES_PER_S_LOW))
    else:
        dmem_bytes = pi_bytes
    cpu_stream = SP_DMA_CPU_STREAM_FACTOR if fmt == "w4_cpu_dequant" else 1.0
    sp_ms = dmem_bytes / SP_DMA_BYTES_PER_S * SP_DMA_PI_SLOWDOWN * cpu_stream * 1e3
    parts = {"rsp_ms": rsp_ms, "pi_ms": pi_ms, "sp_dma_ms": sp_ms, "cpu_ms": cpu_ms}
    return {"format": fmt, "note": FORMATS[fmt]["note"], "pi_bytes": pi_bytes, "dmem_bytes": dmem_bytes, "macs": params,
            "rsp_cycles_per_mac_mean": round(rsp_cycles / params, 4), "cpu_ms_pessimistic": cpu_ms_low,
            **parts, "weights_ms_overlap": max(parts.values()), "weights_ms_serial": sum(parts.values()),
            "bound_by": max(parts, key=parts.get),
            "labels": {"rsp_ms": rsp_cycles_per_mac(fmt)[1], "pi_ms": "FLOOR (MEASURED-PHYS 2.4078 ticks/B)",
                       "sp_dma_ms": "MEASURED-PHYS probe SP DMA 365.53 MB/s x PI factor 1.0785 (x2.228 CPU-stream factor for w4_cpu_dequant), EXTRAPOLATED to bytes/token",
                       "cpu_ms": "EXTRAPOLATED from MEASURED-PHYS CPU 12.2 MB/s (low 7 MB/s); no CPU dequant probe"}}


def token_row(g: ct.Geometry, fmt: str, context: int = 64) -> dict[str, Any]:
    """Weight kernel breakdown + non-weight events (attention SIM-TICK, Falcon Mamba carried over from physical INT16/RSP scan, not a new precision-specific measurement).
    Excludes MLP_norm_other/vocab_head: those are INT4-ROM GEMV residuals already covered by the kernel model."""
    k = kernel_breakdown(g, fmt)
    ev = {e["name"]: e["ms"] for e in ct.predict(g, context)["events"]}
    mamba = sum(v for n, v in ev.items() if n.startswith("Mamba2_"))
    attn = sum(v for n, v in ev.items() if n.startswith("attention_"))
    return {**k, "mamba_fullprec_ms": mamba, "mamba_price_basis": "legacy INT16/RSP scan + CPU prep/gate (SIM carry-over; field name retained)", "attention_ms": attn, "context": context,
            "token_ms_overlap": k["weights_ms_overlap"] + mamba + attn, "token_ms_serial": k["weights_ms_serial"] + mamba + attn}


def format_table(context: int = 64) -> dict[str, Any]:
    out: dict[str, Any] = {"context": context, "label": "SIM-TICK kernel models; see per-field labels", "models": {}}
    for name, g in ct.load_geometries().items():
        rows = [token_row(g, f, context) for f in WEIGHT_FORMATS]
        out["models"][name] = {"rows": rows, "fastest": min(rows, key=lambda r: r["token_ms_overlap"])["format"]}
    return out


def format_table_md(t: dict[str, Any]) -> str:
    lines = [f"# Tick per-token pricing, four weight formats, context {t['context']}", "",
             "ms/token. Weight resources run concurrently (overlap = max, serial = sum) then add attention (SIM-TICK) and Falcon Mamba (SIM carry-over from physical INT16/RSP scan + CPU prep/gate; not W8 FP32 state timing).",
             "RSP=EXTRAPOLATED ledger from MEASURED-PHYS 0.518 cyc/MAC; PI=FLOOR at 2.4078 ticks/B; SP DMA=MEASURED-PHYS 365.53 MB/s x1.0785 PI (x2.228 when the CPU streams); CPU=EXTRAPOLATED from 12.2 MB/s (7 MB/s low).", ""]
    for name, m in t["models"].items():
        lines += [f"## {name} (fastest: {m['fastest']})", "", "| format | RSP | PI | SP DMA | CPU (low) | Mamba | attn | overlap | serial | bound |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in m["rows"]:
            lines.append(f"| {r['format']} | {r['rsp_ms']:.1f} | {r['pi_ms']:.1f} | {r['sp_dma_ms']:.1f} | {r['cpu_ms']:.1f} ({r['cpu_ms_pessimistic']:.1f}) | {r['mamba_fullprec_ms']:.1f} | {r['attention_ms']:.1f} | {r['token_ms_overlap']:.1f} | {r['token_ms_serial']:.1f} | {r['bound_by']} |")
        lines.append("")
    lines += ["Uncertainty: RSP terms +/-30% (ledger not traced; frozen plan puts W8 at 0.962 cyc/MAC, which would still be PI-bound); CPU term +/-70%; PI/SP DMA rates measured, bytes exact from shapes."]
    return "\n".join(lines) + "\n"


def table() -> dict[str, Any]:
    out: dict[str, Any] = {"pi_ticks_per_byte": ct.CURRENT_PI_TICKS_PER_BYTE, "models": {}}
    for name, g in ct.load_geometries().items():
        out["models"][name] = {"read_params": matrix_params(g), "geometry_read_params": _read_params(g), "shape_source": "SIM-TICK exact per-matrix shapes (Mamba2 in/out_proj from d_ssm/heads/d_state)", "formats": [price(g, f) for f in FORMATS if f not in WEIGHT_FORMATS]}
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--formats":
        t = format_table()
        if len(argv) > 2:
            open(argv[1], "w").write(json.dumps(t, indent=2) + "\n")
            open(argv[2], "w").write(format_table_md(t))
        else:
            json.dump(t, sys.stdout, indent=2)
        return 0
    json.dump(table(), sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
