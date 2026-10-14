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

REPO = Path(__file__).resolve().parents[2]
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


def pack_tiles_f16(src: np.ndarray, bits: int = 4) -> bytes:
    qmin, qmax = code_range(bits)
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
    be_half = scale.T.astype(">f2")
    if not np.isfinite(be_half.astype(np.float32)).all() or np.any(be_half == 0):
        raise RuntimeError("FP16 tile scaling would saturate or underflow")
    return code_bytes + be_half.tobytes()


def unpack_tiles_f16(blob: bytes, rows: int, cols: int) -> np.ndarray:
    """Vectorised inverse (independent of the packer's code path): float32 dequantised matrix."""
    rt, ct = rows // 8, cols // 64
    n_code = rows * cols // 2
    if len(blob) != n_code + rt * ct * 2:
        raise ValueError("blob size mismatch")
    words = np.frombuffer(blob[:n_code], dtype=">u2").astype(np.uint16).reshape(ct, rt, 16, 8)  # grp,blk,j,r
    words = words.transpose(0, 1, 3, 2)  # grp, blk, r, j
    nib = np.stack([(words >> (4 * k)) & 15 for k in range(4)], axis=-1).astype(np.int16) - 8  # grp,blk,r,j,k
    codes = nib.reshape(ct, rt, 8, 64)  # grp, blk, r, col-in-tile
    scale = np.frombuffer(blob[n_code:], dtype=">f2").astype(np.float32).reshape(ct, rt)
    deq = codes.astype(np.float32) * scale[:, :, None, None]
    return deq.transpose(1, 2, 0, 3).reshape(rows, cols)  # blk, r, grp, c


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


def dequant_model_weights(model, bits: int, fp16_scale: bool = True) -> dict:
    """Return {param_name: dequantised tensor in the param's own orientation} for every
    tile-quantised tensor the QAT forward touches (attn/ffn matrices, embedding, factorized head)."""
    import torch
    out = {}
    cfg = model.cfg
    for name, p in model.named_parameters():
        quant = (p.dim() == 2 and
                 any(t in name for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                         "down_proj", "embedding.weight", "head_a", "head_b"))
                 and "step_embed" not in name)
        if not quant:
            continue
        if cfg.use_moe and "experts" in name:
            raise NotImplementedError("MoE experts not covered by this parity check")
        w = _w(p)
        transposed = name in ("head_a", "head_b")  # stored (in, out); deployed tiles are (out, in)
        m = w.T if transposed else w
        if fp16_scale:
            d = unpack_tiles_f16(pack_tiles_f16(np.ascontiguousarray(m), bits), *m.shape)
        else:
            qmin, qmax = code_range(bits)
            sc = tile_scales_f32(m, bits)
            t = m.reshape(m.shape[0] // 8, 8, m.shape[1] // 64, 64).swapaxes(1, 2)
            d = (np.clip(np.round(t / sc[:, :, None, None]), qmin, qmax) * sc[:, :, None, None]
                 ).swapaxes(1, 2).reshape(m.shape).astype(np.float32)
        out[name] = torch.from_numpy(np.ascontiguousarray(d.T if transposed else d))
    return out


def parity_check(bits: int = 3, seed: int = 1996, cfg_overrides: dict | None = None, tokenizer: Path | None = None,
                 weight_std: float = 0.05) -> dict:
    """Random-init (seeded) model; QAT-on forward vs QAT-off forward of the dequantised export.

    Weights are re-drawn with std=weight_std so the quantiser is exercised away from toy scales.
    Returns max abs logit diff for FP16-scale export and for the exact-FP32-scale export.
    """
    import torch
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
    from experiments.t64_quality import model as base_mod, t64cs_hybrid as hyb_mod
    saved = (base_mod.fake_quantize_tile_int4, hyb_mod.fake_quantize_tile_int4)
    apply_qat_bits(bits)  # process-global rebinding (bits==4 no-op); restored in finally
    try:
        return _parity_body(bits, seed, cfg_overrides, tokenizer, weight_std)
    finally:
        base_mod.fake_quantize_tile_int4, hyb_mod.fake_quantize_tile_int4 = saved


def _parity_body(bits, seed, cfg_overrides, tokenizer, weight_std) -> dict:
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
            if p.dim() == 2 and "step_embed" not in n:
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
    result = {"bits": bits, "head_rank": cfg.get("head_rank"), "n_prompts": len(seqs),
              "tokenizer": str(tpath) if tok is not None else None}
    with torch.no_grad():
        m.enable_qat(True)
        ref = [m(torch.tensor([s]))[0] for s in seqs]
        for label, fp16 in (("fp16_scale_export", True), ("fp32_scale_export", False)):
            deq = dequant_model_weights(m, bits, fp16)
            m2 = T64CSHybrid(T64CSConfig(**cfg)).eval()
            sd = {k: v.clone() for k, v in m.state_dict().items()}
            sd.update(deq)
            m2.load_state_dict(sd, strict=True)
            m2.enable_qat(False)
            diffs = [float((m2(torch.tensor([s]))[0] - r).abs().max()) for s, r in zip(seqs, ref)]
            result[label] = {"max_abs_logit_diff": max(diffs), "per_prompt_max": diffs,
                             "ref_logit_absmax": max(float(r.abs().max()) for r in ref)}
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--head-rank", type=int, default=None)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    r = parity_check(a.bits, cfg_overrides={"head_rank": a.head_rank} if a.head_rank else None)
    print(json.dumps(r, indent=1))
    if a.json:
        a.json.write_text(json.dumps(r, indent=1) + "\n")
