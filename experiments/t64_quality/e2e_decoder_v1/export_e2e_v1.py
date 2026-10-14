#!/usr/bin/env python3
"""Export the L30_resident_core checkpoint to the e2e decoder v1 blob (create-only).

INT4 8x64 tiles use the QAT fake-quant contract exactly (scale=max|tile|/7 in
fp32, codes=clamp(round(w/scale),-8,7)); scales are re-encoded as BE signed
Q0.15 (round-to-nearest, must stay in 1..32767). Norm gammas, step embeddings
and RoPE tables are stored as big-endian float32 (bit-reproducible constants).
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.e2e_decoder_v1 import blobfmt as B  # noqa: E402


def sha256(b: bytes) -> str: return hashlib.sha256(b).hexdigest()


def quantize_tiles(w: torch.Tensor):
    rows, cols = w.shape
    t = w.view(rows // 8, 8, cols // 64, 64).permute(0, 2, 1, 3)
    scales = torch.clamp(t.abs().amax(dim=(-2, -1), keepdim=True) / 7.0, min=1e-8)
    codes = torch.clamp(torch.round(t / scales), -8.0, 7.0)
    codes = codes.permute(0, 2, 1, 3).reshape(rows, cols).to(torch.int8).numpy()
    return codes, scales.squeeze(-1).squeeze(-1).numpy()  # scales [r8, G] fp32


def q15(scales: np.ndarray, name: str):
    q = np.rint(scales.astype(np.float64) * 32768.0).astype(np.int64)
    if q.min() < 1 or q.max() > 32767:
        raise ValueError(f"{name}: Q0.15 scale out of range ({q.min()}..{q.max()})")
    err = np.abs(q / 32768.0 - scales) / scales
    return q, float(err.max())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--receipt-sha256", required=True, help="checkpoint_sha256 from receipt.json")
    ap.add_argument("--output", type=Path, required=True, help="create-only directory")
    a = ap.parse_args()
    raw = a.checkpoint.read_bytes()
    if sha256(raw) != a.receipt_sha256:
        raise SystemExit("checkpoint SHA mismatch vs receipt")
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    cfg = ck["arch_config"]
    assert cfg["n_groups"] == 1 and cfg["n_physical_layers"] == 3 and cfg["loops"] == 4 and cfg["kv_share_loops"]
    assert not cfg["use_moe"] and not cfg["use_engram"] and cfg.get("head_rank") is None
    names = {"wq": "attn.q_proj", "wk": "attn.k_proj", "wv": "attn.v_proj", "wo": "attn.o_proj",
             "wg": "shared_ffn.gate_proj", "wu": "shared_ffn.up_proj", "wd": "shared_ffn.down_proj"}
    sections, stats = {}, {}
    for l in range(B.LAYERS):
        for m in B.MATS:
            w = sd[f"blocks.{l}.{names[m]}.weight"].float()
            assert tuple(w.shape) == B.MAT_SHAPE[m]
            codes, sc = quantize_tiles(w)
            qs, err = q15(sc, f"L{l}.{m}")
            cb, sb = B.pack_tiles(codes, qs)
            sections[f"L{l}.{m}.codes"], sections[f"L{l}.{m}.scales"] = cb, sb
            stats[f"L{l}.{m}"] = {"max_q15_rel_err": err, "scale_min": float(sc.min()), "scale_max": float(sc.max())}
    w = sd["embedding.weight"].float()
    codes, sc = quantize_tiles(w)
    qs, err = q15(sc, "emb")
    sections["emb.codes"], sections["emb.scales"] = B.pack_tiles(codes, qs)
    stats["emb"] = {"max_q15_rel_err": err, "scale_min": float(sc.min()), "scale_max": float(sc.max())}

    def f32be(t): return np.ascontiguousarray(t.detach().float().numpy()).astype(">f4").tobytes()
    sections["attn_norm"] = f32be(torch.stack([sd[f"blocks.{l}.attn_norm.weight"] for l in range(3)]))
    sections["ffn_norm"] = f32be(torch.stack([sd[f"blocks.{l}.ffn_norm.weight"] for l in range(3)]))
    sections["final_norm"] = f32be(sd["final_norm.weight"])
    sections["step_embed"] = f32be(sd["step_embed.weight"])
    from experiments.t64_quality.model import RotaryEmbedding
    rope = RotaryEmbedding(64, max_seq_len=512, base=cfg["rope_base"])
    sections["rope_cos"] = f32be(rope.cos_cached[:B.CTX, :32])
    sections["rope_sin"] = f32be(rope.sin_cached[:B.CTX, :32])

    table, payload, off = [], bytearray(), B.HEADER_BYTES
    for name in B.ENTRY_NAMES:
        data = sections[name]
        pad = (-off) % 64
        payload += b"\0" * pad; off += pad
        table.append((off, len(data))); payload += data; off += len(data)
    head = bytearray(B.MAGIC + struct.pack(">II", len(table), 0))
    for o, s in table: head += struct.pack(">II", o, s)
    head += b"\0" * (B.HEADER_BYTES - len(head))
    blob = bytes(head) + bytes(payload)
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "weights.bin").write_bytes(blob)
    manifest = {"schema": "tensor64-e2e-decoder-weights-v1", "blob_sha256": sha256(blob), "blob_bytes": len(blob),
                "checkpoint_sha256": a.receipt_sha256, "checkpoint_step": ck["step"], "arch_config": cfg,
                "entries": {n: {"offset": o, "bytes": s, "sha256": sha256(sections[n])} for n, (o, s) in zip(B.ENTRY_NAMES, table)},
                "q15_stats": stats, "scale_format": "BE signed Q0.15 = round(fp32_scale*32768)",
                "float_tables": "big-endian float32 (norm gammas, step embeddings, RoPE cos/sin[128][32] from torch RotaryEmbedding)"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"blob": str(out / "weights.bin"), "sha256": manifest["blob_sha256"], "bytes": len(blob),
                      "max_q15_rel_err": max(v["max_q15_rel_err"] for v in stats.values())}, indent=1))


if __name__ == "__main__":
    main()
