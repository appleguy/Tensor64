#!/usr/bin/env python3
"""Bits-parametrised 8x64-tile FP16-scale exporter (INT4 byte-identical, INT3 option) + CPU parity.

Generalises export_real_G3_group_int4_v1.pack_int4_f16_tiles. bits=4 reproduces that
function byte-for-byte (tested). bits=3 matches qat_bits_v1.fake_quantize_tile_bits(w, 3):
scale = max|tile| / 3, codes = clamp(round(w/scale), -4, 3)  (asymmetric [-4,3]).

BYTE COST (honest): INT3 codes are stored NIBBLE-ALIGNED (code + 8 in a 4-bit field, so
values 4..11 are legal, but because scale=absmax/3 the code -4 is never emitted: used codes are -3..3), i.e. the SAME bytes as INT4: rows*cols/2 + 2 B/tile. The existing
RSP lane decoder (signed = nibble - 8, times BE FP16 scale) decodes it unchanged, but INT3
buys NO streamed-byte saving in this format; it only changes the quantisation grid. A true
3-bit-dense packing would be rows*cols*3/8 + 2 B/tile (25% smaller) and needs a new decoder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def code_range(bits: int) -> tuple[float, float]:
    if bits not in (3, 4):
        raise ValueError("bits must be 3 or 4")
    qmax = float(2 ** (bits - 1) - 1)
    return -qmax - 1.0, qmax


def tile_scales_f32(src: np.ndarray, bits: int) -> np.ndarray:
    """(row_tiles, col_tiles) float32 scales, identical arithmetic to the torch fake-quant."""
    _, qmax = code_range(bits)
    rows, cols = src.shape
    tiles = src.astype(np.float32).reshape(rows // 8, 8, cols // 64, 64).swapaxes(1, 2)
    return np.maximum(np.abs(tiles).max(axis=(2, 3)) / np.float32(qmax), np.float32(1e-8)).astype(np.float32)


def _scale_format_name(scale_format: str) -> str:
    if not isinstance(scale_format, str) or scale_format not in ("fp16", "q15"):
        raise ValueError("scale_format must be 'fp16' or 'q15'")
    return scale_format


def pack_tiles(src: np.ndarray, bits: int = 4, scale_format: str = "fp16") -> bytes:
    """Pack RSP-laned codes with FP16 (default) or signed BE Q0.15 tile scales."""
    qmin, qmax = code_range(bits)
    scale_format = _scale_format_name(scale_format)
    if src.ndim != 2 or not np.isfinite(src).all():
        raise ValueError("matrix must be finite and 2D")
    rows, cols = src.shape
    if rows % 8 or cols % 64:
        raise ValueError("tile dimensions must be 8x64")
    rt, ct = rows // 8, cols // 64
    tiles = src.astype(np.float32).reshape(rt, 8, ct, 64).swapaxes(1, 2)
    scale = tile_scales_f32(src, bits)
    codes = np.clip(np.round(tiles / scale[:, :, None, None]), qmin, qmax).astype(np.int8)
    u = (codes + 8).astype(np.uint8)  # nibble offset 8 (decoder: signed = nibble - 8)
    g = u.transpose(1, 0, 2, 3).reshape(ct, rt, 8, 16, 4)
    words = (g[..., 0].astype(np.uint16) | (g[..., 1].astype(np.uint16) << 4) |
             (g[..., 2].astype(np.uint16) << 8) | (g[..., 3].astype(np.uint16) << 12))
    code_bytes = words.transpose(0, 1, 3, 2).astype(">u2").tobytes()
    nonzero_codes = np.any(codes != 0, axis=(-2, -1))
    if scale_format == "fp16":
        be_scale = scale.T.astype(">f2")
        decoded_scale = be_scale.astype(np.float32).T
        if not np.isfinite(decoded_scale).all() or np.any((decoded_scale == 0) & nonzero_codes):
            raise RuntimeError("FP16 scale underflow is allowed only for an all-zero tile")
    else:
        # Codes above deliberately use the original FP32 QAT scale. Q0.15
        # changes only the serialized scale; it does not alter code selection.
        q15 = np.rint(scale.astype(np.float64) * 32768.0)
        nonzero_tiles = np.any(tiles != 0, axis=(-2, -1))
        q15 = np.where(nonzero_tiles, q15, 0)
        if (not np.isfinite(q15).all() or np.any(q15 < 0) or np.any(q15 > 32767) or
                np.any((q15 == 0) & nonzero_tiles)):
            raise ValueError("Q0.15 zero is reserved for all-zero tiles; other scales must fit signed16")
        be_scale = q15.T.astype(">i2")
    return code_bytes + be_scale.tobytes()


def pack_tiles_f16(src: np.ndarray, bits: int = 4) -> bytes:
    """Backward-compatible FP16-scale exporter; output remains byte-identical."""
    return pack_tiles(src, bits, scale_format="fp16")


def pack_tiles_q15(src: np.ndarray, bits: int = 4) -> bytes:
    """Pack the same codes with signed BE Q0.15 scale metadata."""
    return pack_tiles(src, bits, scale_format="q15")


def _decode_code_matrix(code_blob: bytes, rows: int, cols: int) -> np.ndarray:
    rt, ct = rows // 8, cols // 64
    n_code = rows * cols // 2
    if len(code_blob) != n_code:
        raise ValueError("code blob size mismatch")
    words = np.frombuffer(code_blob, dtype=">u2").astype(np.uint16).reshape(ct, rt, 16, 8)
    words = words.transpose(0, 1, 3, 2)
    nib = np.stack([(words >> (4 * k)) & 15 for k in range(4)], axis=-1).astype(np.int16) - 8
    return nib.reshape(ct, rt, 8, 64).transpose(1, 2, 0, 3).reshape(rows, cols).astype(np.int8)


def bridge_fp16_blob_to_q15(blob: bytes, rows: int, cols: int) -> bytes:
    """Convert stored BE FP16 tile scales to BE signed Q0.15, preserving code bytes.

    An all-zero code tile uses a zero scale sentinel. Any nonzero code tile must
    have a positive FP16 scale that is representable in Q0.15; underflow fails closed.
    """
    if rows <= 0 or cols <= 0 or rows % 8 or cols % 64:
        raise ValueError("tile dimensions must be positive multiples of 8x64")
    n_code = rows * cols // 2
    if len(blob) != n_code + (rows // 8) * (cols // 64) * 2:
        raise ValueError("blob size mismatch")
    codes = _decode_code_matrix(blob[:n_code], rows, cols)
    tile_codes = codes.reshape(rows // 8, 8, cols // 64, 64).swapaxes(1, 2)
    nonzero_codes = np.any(tile_codes != 0, axis=(-2, -1))
    stored = np.frombuffer(blob[n_code:], dtype=">f2").astype(np.float32).reshape(cols // 64, rows // 8).T
    if not np.isfinite(stored).all() or np.any(stored < 0):
        raise ValueError("stored FP16 scale must be finite and nonnegative")
    if np.any((stored == 0) & nonzero_codes):
        raise ValueError("zero FP16 scale is valid only for an all-zero code tile")
    q15 = np.rint(stored.astype(np.float64) * 32768.0)
    if not np.isfinite(q15).all() or np.any(q15 > 32767) or np.any((stored > 0) & (q15 < 1)):
        raise ValueError("positive FP16 scale is not representable as signed Q0.15")
    if np.any((q15 == 0) & nonzero_codes):
        raise ValueError("Q0.15 zero is valid only for an all-zero code tile")
    return blob[:n_code] + q15.T.astype(">i2").tobytes()


def q6_tile_accumulate(dot: np.ndarray | int, scale_q15: np.ndarray | int) -> np.ndarray:
    """Exact per-tile Q6 result: floor(dot * Q0.15 / 512), including negatives."""
    d = np.asarray(dot, dtype=np.int64)
    s = np.asarray(scale_q15, dtype=np.int64)
    if np.any(s < 0) or np.any(s > 32767):
        raise ValueError("Q0.15 scale is outside the signed nonnegative range")
    if np.any((s == 0) & (d != 0)):
        raise ValueError("zero scale sentinel requires a zero tile dot")
    return np.floor_divide(d * s, 512)


def pack_rows_int4_fp16(src: np.ndarray) -> bytes:
    """Pack 64-wide Engram rows as 32 low-nibble-first bytes plus BE FP16 scale."""
    if src.ndim != 2 or src.shape[1] != 64 or not np.isfinite(src).all():
        raise ValueError("Engram rows must be a finite matrix with width 64")
    w = src.astype(np.float32)
    scales = np.maximum(np.abs(w).max(axis=1, keepdims=True), np.float32(1e-8)) / np.float32(7.0)
    codes = np.clip(np.round(w / scales), -8, 7).astype(np.int8)
    nibbles = (codes + 8).astype(np.uint8)
    code_bytes = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
    scales[np.all(w == 0, axis=1)] = 0.0
    scale_bytes = scales[:, 0].astype(">f2")
    stored = scale_bytes.astype(np.float32)
    zero_rows = np.all(codes == 0, axis=1)
    if not np.isfinite(stored).all() or np.any((stored == 0) & ~zero_rows):
        raise ValueError("FP16 row-scale underflow is allowed only for an all-zero code row")
    return np.concatenate((code_bytes, scale_bytes.view(np.uint8).reshape(-1, 2)), axis=1).tobytes()


def unpack_rows_int4_fp16(blob: bytes, rows: int) -> np.ndarray:
    """Decode the Engram row format independently of the packer's quantization path."""
    if rows <= 0 or len(blob) != rows * 34:
        raise ValueError("Engram row blob size mismatch")
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(rows, 34)
    packed = raw[:, :32]
    nib = np.empty((rows, 64), dtype=np.int16)
    nib[:, 0::2] = packed & 15
    nib[:, 1::2] = packed >> 4
    codes = nib - 8
    scales = raw[:, 32:34].copy().view(">f2").reshape(rows).astype(np.float32)
    zero_rows = np.all(codes == 0, axis=1)
    if not np.isfinite(scales).all() or np.any(scales < 0) or np.any((scales == 0) & ~zero_rows):
        raise ValueError("zero FP16 row scale is valid only for an all-zero code row")
    return (codes.astype(np.float32) * scales[:, None]).astype(np.float32)


def unpack_tiles(blob: bytes, rows: int, cols: int, scale_format: str = "fp16") -> np.ndarray:
    """Vectorised inverse (independent of the packer's code path): float32 dequantised matrix."""
    scale_format = _scale_format_name(scale_format)
    if rows <= 0 or cols <= 0 or rows % 8 or cols % 64:
        raise ValueError("tile dimensions must be positive multiples of 8x64")
    rt, ct = rows // 8, cols // 64
    n_code = rows * cols // 2
    if len(blob) != n_code + rt * ct * 2:
        raise ValueError("blob size mismatch")
    code_matrix = _decode_code_matrix(blob[:n_code], rows, cols)
    codes = code_matrix.reshape(rt, 8, ct, 64).swapaxes(1, 2)  # row-tile, group, row, column
    if scale_format == "fp16":
        scale = np.frombuffer(blob[n_code:], dtype=">f2").astype(np.float32).reshape(ct, rt).T
        if not np.isfinite(scale).all() or np.any(scale < 0):
            raise ValueError("FP16 tile scales must be finite and nonnegative")
    else:
        q15 = np.frombuffer(blob[n_code:], dtype=">i2").astype(np.int32).reshape(ct, rt).T
        if np.any(q15 < 0):
            raise ValueError("Q0.15 tile scales must be nonnegative signed16 values")
        scale = q15.astype(np.float32) / np.float32(32768.0)
    nonzero_codes = np.any(codes != 0, axis=(-2, -1))
    if np.any((scale == 0) & nonzero_codes):
        raise ValueError("zero scale is valid only for an all-zero code tile")
    deq = codes.astype(np.float32) * scale[:, :, None, None]
    return deq.transpose(0, 2, 1, 3).reshape(rows, cols)  # row-tile, row, group, col


def unpack_tiles_f16(blob: bytes, rows: int, cols: int) -> np.ndarray:
    """Backward-compatible FP16-scale decoder."""
    return unpack_tiles(blob, rows, cols, scale_format="fp16")


def unpack_tiles_q15(blob: bytes, rows: int, cols: int) -> np.ndarray:
    """Decode signed BE Q0.15 scale metadata to float32 weights."""
    return unpack_tiles(blob, rows, cols, scale_format="q15")


def packed_bytes(rows: int, cols: int, bits: int = 4, dense3: bool = False) -> int:
    tiles = (rows // 8) * (cols // 64) * 2
    return (rows * cols * 3 // 8 if (bits == 3 and dense3) else rows * cols // 2) + tiles


# ---- CPU parity: dequantised export vs QAT fake-quant forward -------------------------------

PROMPTS = [
    "What is the capital of France?", "Why is the sky blue?", "How many legs does a spider have?",
    "Who wrote Romeo and Juliet?", "What do plants need to grow?", "What is water made of?",
    "Which planet is closest to the sun?", "Why do we sleep?",
]


def _w(t):  # torch param -> numpy float32 in deployed (out, in) orientation handled by caller
    return t.detach().cpu().float().numpy()


def _record_routes(model):
    """Install a temporary _route wrapper; return the original and CPU route receipts."""
    original = model._route
    trace = []

    def wrapped(router, h, collect_stats=True):
        out = original(router, h, collect_stats=collect_stats)
        trace.append((router, out[0].detach().cpu().clone(), out[1].detach().cpu().clone()))
        return out

    model._route = wrapped
    return original, trace


def _replay_routes(model, expected):
    """Use the reference model's top-k ids and weights to isolate packed math from route flips."""
    original = model._route
    cursor = 0

    def wrapped(router, h, collect_stats=True):
        nonlocal cursor
        if cursor >= len(expected):
            raise RuntimeError("packed model made more router calls than the QAT reference")
        expected_router, idx, weights = expected[cursor]
        if router != expected_router:
            raise RuntimeError(f"packed model router order mismatch: {router} != {expected_router}")
        cursor += 1
        out = original(router, h, collect_stats=collect_stats)
        return idx.to(h.device), weights.to(h.device), *out[2:]

    model._route = wrapped
    return original, lambda: cursor


def dequant_model_weights(model, bits: int, fp16_scale: bool = True, *, scale_format: str | None = None) -> dict:
    """Return {param_name: dequantised tensor in the param's own orientation} for every
    packed tensor the selected QAT forward touches (including stacked MoE experts and INT4 Engram rows)."""
    import torch
    fmt = scale_format if scale_format is not None else ("fp16" if fp16_scale else "fp32")
    if not isinstance(fmt, str) or fmt not in ("fp16", "q15", "fp32"):
        raise ValueError("scale_format must be 'fp16', 'q15', or 'fp32'")

    def matrix_dequant(m: np.ndarray) -> np.ndarray:
        if m.ndim != 2 or m.shape[0] % 8:
            raise ValueError(f"packed matrix must have 8-row tiles, got {m.shape}")
        rows, cols = m.shape
        padded_cols = (cols + 63) // 64 * 64
        mp = np.pad(m, ((0, 0), (0, padded_cols - cols))) if padded_cols != cols else m
        if fmt == "fp32":
            qmin, qmax = code_range(bits)
            sc = tile_scales_f32(mp, bits)
            tiled = mp.reshape(rows // 8, 8, padded_cols // 64, 64).swapaxes(1, 2)
            full = (np.clip(np.round(tiled / sc[:, :, None, None]), qmin, qmax) * sc[:, :, None, None]
                    ).swapaxes(1, 2).reshape(rows, padded_cols).astype(np.float32)
        else:
            packed = pack_tiles(np.ascontiguousarray(mp), bits, scale_format=fmt)
            full = unpack_tiles(packed, rows, padded_cols, scale_format=fmt)
        return np.ascontiguousarray(full[:, :cols], dtype=np.float32)

    out = {}
    cfg = model.cfg
    for name, p in model.named_parameters():
        if name.startswith("engram.tables.") and cfg.engram_v2 is not None:
            table_bits = int(cfg.engram_v2.get("table_bits", 8))
            if table_bits == 4:
                rows = _w(p)
                if fmt == "fp32":
                    scale = np.maximum(np.abs(rows).max(axis=1, keepdims=True), np.float32(1e-8)) / np.float32(7.0)
                    codes = np.clip(np.round(rows / scale), -8, 7)
                    deq = (codes * scale).astype(np.float32)
                else:
                    deq = unpack_rows_int4_fp16(pack_rows_int4_fp16(rows), rows.shape[0])
                out[name] = torch.from_numpy(np.ascontiguousarray(deq))
            elif table_bits != 16:
                raise NotImplementedError(f"Engram table_bits={table_bits} has no packed QAT parity path")
            continue
        if p.dim() == 3 and ".experts.w_" in name:
            w = _w(p)
            e, din, dout = w.shape
            flattened = w.transpose(0, 2, 1).reshape(e * dout, din)
            deq = matrix_dequant(flattened).reshape(e, dout, din).transpose(0, 2, 1)
            out[name] = torch.from_numpy(np.ascontiguousarray(deq))
            continue
        quant = (p.dim() == 2 and
                 any(t in name for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                         "down_proj", "embedding.weight", "head_a", "head_b"))
                 and "step_embed" not in name)
        if not quant:
            continue
        w = _w(p)
        transposed = name in ("head_a", "head_b")  # stored (in, out); deployed tiles are (out, in)
        m = w.T if transposed else w
        d = matrix_dequant(np.ascontiguousarray(m))
        out[name] = torch.from_numpy(np.ascontiguousarray(d.T if transposed else d))
    return out


def parity_check(bits: int = 3, seed: int = 1996, cfg_overrides: dict | None = None, tokenizer: Path | None = None,
                 weight_std: float = 0.05, scale_format: str = "fp16") -> dict:
    """Random-init (seeded) model; QAT-on forward vs QAT-off forward of the dequantised export.

    Weights are re-drawn with std=weight_std so the quantiser is exercised away from toy scales.
    Returns max abs logit diff for the selected serialized-scale export and exact-FP32-scale export.
    """
    import torch
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
    from experiments.t64_quality import model as base_mod, t64cs_hybrid as hyb_mod
    scale_format = _scale_format_name(scale_format)
    saved = (base_mod.fake_quantize_tile_int4, hyb_mod.fake_quantize_tile_int4)
    apply_qat_bits(bits)  # process-global rebinding (bits==4 no-op); restored in finally
    try:
        return _parity_body(bits, seed, cfg_overrides, tokenizer, weight_std, scale_format)
    finally:
        base_mod.fake_quantize_tile_int4, hyb_mod.fake_quantize_tile_int4 = saved


def _parity_body(bits, seed, cfg_overrides, tokenizer, weight_std, scale_format) -> dict:
    import torch
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
    cfg = dict(vocab_size=8192, d_model=512, n_heads=8, n_kv_heads=2, head_dim=64, n_physical_layers=2, loops=2,
               n_groups=1, shared_ffn_hidden=1024, use_moe=False, use_engram=False, kv_share_loops=True,
               core_resident=True, max_seq_len=256)
    cfg.update(cfg_overrides or {})
    torch.manual_seed(seed)
    m = T64CSHybrid(T64CSConfig(**cfg)).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2 and "step_embed" not in n:
                p.copy_(torch.randn_like(p) * weight_std)
    tok = None
    tpath = tokenizer or (REPO / "experiments/t64_quality/tokenizer.json")
    if tpath.is_file():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tpath))
    seqs = []
    for q in PROMPTS:
        ids = (tok.encode("User: " + q + "\nAssistant:", add_special_tokens=False).ids
               if tok is not None else [(7 * i + len(q)) % cfg["vocab_size"] for i in range(20)])
        seqs.append([i % cfg["vocab_size"] for i in ids][: cfg["max_seq_len"]])
    if scale_format not in ("fp16", "q15"):
        raise ValueError("scale_format must be 'fp16' or 'q15'")
    result = {"bits": bits, "scale_format": scale_format, "head_rank": cfg.get("head_rank"), "n_prompts": len(seqs),
              "tokenizer": str(tpath) if tok is not None else None}
    with torch.no_grad():
        m.enable_qat(True)
        if cfg.get("use_moe"):
            m_route_original, ref_routes = _record_routes(m)
        else:
            m_route_original, ref_routes = None, []
        ref = [m(torch.tensor([s]))[0] for s in seqs]
        if m_route_original is not None:
            m._route = m_route_original
        for label, fmt in ((f"{scale_format}_scale_export", scale_format), ("fp32_scale_export", "fp32")):
            deq = dequant_model_weights(m, bits, scale_format=fmt)
            if label == f"{scale_format}_scale_export":
                result["packed_tensor_count"] = len(deq)
                result["packed_parameter_elements"] = sum(int(v.numel()) for v in deq.values())
                result["packed_tensor_names"] = sorted(deq)
            m2 = T64CSHybrid(T64CSConfig(**cfg)).eval()
            m2.load_state_dict(m.state_dict(), strict=True)
            with torch.no_grad():
                target_params = dict(m2.named_parameters())
                for name, value in deq.items():
                    target_params[name].copy_(value.to(dtype=target_params[name].dtype))
            del target_params, deq
            m2.enable_qat(False)
            if cfg.get("use_moe"):
                m2_route_original, target_routes = _record_routes(m2)
            else:
                m2_route_original, target_routes = None, []
            target_logits = [m2(torch.tensor([s]))[0] for s in seqs]
            if m2_route_original is not None:
                m2._route = m2_route_original
            diffs = [float((got - r).abs().max()) for got, r in zip(target_logits, ref)]
            result[label] = {"max_abs_logit_diff": max(diffs), "per_prompt_max": diffs,
                             "ref_logit_absmax": max(float(r.abs().max()) for r in ref)}
            if m2_route_original is not None:
                if len(target_routes) != len(ref_routes):
                    raise RuntimeError("QAT and packed model router call counts differ")
                route_changes = 0
                route_assignments = 0
                for ref_route, got_route in zip(ref_routes, target_routes):
                    if ref_route[0] != got_route[0] or ref_route[1].shape != got_route[1].shape:
                        raise RuntimeError("QAT and packed model route trace shape/order mismatch")
                    route_changes += int((ref_route[1].numpy() != got_route[1].numpy()).sum())
                    route_assignments += int(ref_route[1].numel())
                fixed_original, route_cursor = _replay_routes(m2, ref_routes)
                fixed_logits = [m2(torch.tensor([s]))[0] for s in seqs]
                m2._route = fixed_original
                if route_cursor() != len(ref_routes):
                    raise RuntimeError("packed model used fewer router calls than the QAT reference")
                fixed_diffs = [float((got - r).abs().max()) for got, r in zip(fixed_logits, ref)]
                result[label]["routing"] = {
                    "changed_assignments": route_changes,
                    "total_assignments": route_assignments,
                    "changed_fraction": route_changes / route_assignments if route_assignments else 0.0,
                    "fixed_reference_route_max_abs_logit_diff": max(fixed_diffs),
                    "fixed_reference_route_per_prompt_max": fixed_diffs,
                }
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--head-rank", type=int, default=None)
    ap.add_argument("--scale-format", choices=("fp16", "q15"), default="fp16")
    ap.add_argument("--arch-file", type=Path, default=None,
                    help="optional T64CS architecture JSON; vocab/max_seq_len must be included or defaults are used")
    ap.add_argument("--tokenizer", type=Path, default=None,
                    help="optional tokenizer JSON used to create parity input sequences")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    cfg_overrides = {"head_rank": a.head_rank} if a.head_rank else {}
    if a.arch_file:
        arch = json.loads(a.arch_file.read_text(encoding="utf-8"))
        vocab_size = arch.pop("vocab_size", None)
        max_seq_len = arch.pop("max_seq_len", None)
        if vocab_size is not None:
            cfg_overrides["vocab_size"] = vocab_size
        if max_seq_len is not None:
            cfg_overrides["max_seq_len"] = max_seq_len
        cfg_overrides.update(arch)
    r = parity_check(a.bits, cfg_overrides=cfg_overrides or None, tokenizer=a.tokenizer,
                     scale_format=a.scale_format)
    print(json.dumps(r, indent=1))
    if a.json:
        a.json.write_text(json.dumps(r, indent=1) + "\n")
