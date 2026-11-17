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


def table() -> dict[str, Any]:
    out: dict[str, Any] = {"pi_ticks_per_byte": ct.CURRENT_PI_TICKS_PER_BYTE, "models": {}}
    for name, g in ct.load_geometries().items():
        out["models"][name] = {"read_params": matrix_params(g), "geometry_read_params": _read_params(g), "shape_source": "SIM-TICK exact per-matrix shapes (Mamba2 in/out_proj from d_ssm/heads/d_state)", "formats": [price(g, f) for f in FORMATS]}
    return out


def main(argv: list[str] | None = None) -> int:
    json.dump(table(), sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
