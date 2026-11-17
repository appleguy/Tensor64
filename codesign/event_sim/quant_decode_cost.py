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
FORMATS: dict[str, dict[str, Any]] = {
    "int4_8x64_tile_anchor": {"bits": 4, "scale_bytes": 1, "group": 256, "lut": 0, "note": "existing floor: INT4 + 1 scale byte/256"},
    "int8_per_channel": {"bits": 8, "scale_bytes": 2, "group": "row", "lut": 0, "note": "fp16 scale per output row"},
    "int4_group32": {"bits": 4, "scale_bytes": 2, "group": 32, "lut": 0, "note": "fp16 scale per 32 weights"},
    "int4_group64": {"bits": 4, "scale_bytes": 2, "group": 64, "lut": 0, "note": "fp16 scale per 64 weights"},
    "codebook16_row_scale": {"bits": 4, "scale_bytes": 2, "group": "row", "lut": 16 * 2, "note": "16-entry fp16 codebook per matrix, fp16 row scale"},
    "codebook256_row_scale": {"bits": 8, "scale_bytes": 2, "group": "row", "lut": 256 * 2, "note": "256-entry fp16 codebook per matrix, fp16 row scale"},
}


def _read_params(g: ct.Geometry) -> int:
    """Parameters streamed per token: all weights, minus an untied embedding (one-row gather)."""
    embedding = g.embedding_shape[0] * g.embedding_shape[1]
    return g.num_parameters if g.tie_word_embeddings else g.num_parameters - embedding


def _matrix_count(g: ct.Geometry) -> int:
    per_layer = len(g.attention_shapes) + len(g.mlp_shapes)
    if g.model_type == "falcon_h1":
        per_layer += 2  # Mamba2 in_proj/out_proj (shapes not pinned in geometry; approximation)
    return per_layer * g.num_hidden_layers + 1  # + output head


def price(g: ct.Geometry, fmt: str) -> dict[str, Any]:
    spec = FORMATS[fmt]
    params = _read_params(g)
    scales = params // g.hidden_size if spec["group"] == "row" else -(-params // spec["group"])  # row count approximated by params/hidden
    weight_bytes = -(-params * spec["bits"] // 8)
    scale_bytes = scales * spec["scale_bytes"]
    lut_bytes = spec["lut"] * _matrix_count(g)
    total = weight_bytes + scale_bytes + lut_bytes
    pi_ms = total * ct.CURRENT_PI_TICKS_PER_BYTE / ct.TICKS_PER_MS
    return {
        "format": fmt, "note": spec["note"], "bits_per_weight": round(total * 8 / params, 4),
        "bytes_per_token": total, "pi_floor_ms": round(pi_ms, 2), "label": "FLOOR",
        "decode_work": {"elements": params, "scale_loads": scales, "lut_lookups": params if spec["lut"] else 0,
                        "label": "DECODE-WORK (unpriced; needs RSP/CPU probe)"},
        "required_decode_melem_per_s": round(params / (pi_ms / 1000) / 1e6, 2),
    }


def table() -> dict[str, Any]:
    out: dict[str, Any] = {"pi_ticks_per_byte": ct.CURRENT_PI_TICKS_PER_BYTE, "models": {}}
    for name, g in ct.load_geometries().items():
        out["models"][name] = {"read_params": _read_params(g), "formats": [price(g, f) for f in FORMATS]}
    return out


def main(argv: list[str] | None = None) -> int:
    json.dump(table(), sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
