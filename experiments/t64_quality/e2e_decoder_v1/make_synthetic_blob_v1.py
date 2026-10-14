#!/usr/bin/env python3
"""Create-only synthetic (seeded random) e2e decoder weight blob for timing/shape experiments.

Same T64E2E01 layout as export_e2e_v1.py but weights are Gaussian, NOT trained: valid only for
timing and numerical self-check (bit-exact CPU/RSP/N64 vs sim_e2e_v1.py), never for quality.
Shape comes from blobfmt (env T64_E2E_F / T64_E2E_LOOPS).
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.e2e_decoder_v1 import blobfmt as B  # noqa: E402


def sha256(b: bytes) -> str: return hashlib.sha256(b).hexdigest()


def rand_mat(rng, rows, cols, std):
    w = rng.normal(0.0, std, (rows, cols)).astype(np.float32)
    t = w.reshape(rows // 8, 8, cols // 64, 64).transpose(0, 2, 1, 3)
    sc = np.maximum(np.abs(t).max(axis=(-2, -1), keepdims=True) / np.float32(7.0), np.float32(1e-8))
    codes = np.clip(np.rint(t / sc), -8, 7).transpose(0, 2, 1, 3).reshape(rows, cols).astype(np.int8)
    q = np.rint(sc.squeeze(-1).squeeze(-1).astype(np.float64) * 32768.0).astype(np.int64)
    assert q.min() >= 1 and q.max() <= 32767
    return B.pack_tiles(codes, q)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sections = {}
    for l in range(B.LAYERS):
        for m in B.MATS:
            r, c = B.MAT_SHAPE[m]
            sections[f"L{l}.{m}.codes"], sections[f"L{l}.{m}.scales"] = rand_mat(rng, r, c, 0.5 / np.sqrt(c))
    sections["emb.codes"], sections["emb.scales"] = rand_mat(rng, B.VOCAB, B.D, 0.1)

    def f32be(x): return np.ascontiguousarray(x, dtype=np.float32).astype(">f4").tobytes()
    sections["attn_norm"] = f32be(1.0 + 0.1 * rng.normal(size=(3, 512)))
    sections["ffn_norm"] = f32be(1.0 + 0.1 * rng.normal(size=(3, 512)))
    sections["final_norm"] = f32be(1.0 + 0.1 * rng.normal(size=512))
    sections["step_embed"] = f32be(0.1 * rng.normal(size=(B.STEPS, 512)))
    pos = np.arange(B.CTX, dtype=np.float64)[:, None]
    inv = 10000.0 ** (-np.arange(32, dtype=np.float64) / 32.0)[None, :]
    sections["rope_cos"] = f32be(np.cos(pos * inv)); sections["rope_sin"] = f32be(np.sin(pos * inv))
    table, payload, off = [], bytearray(), B.HEADER_BYTES
    for name in B.ENTRY_NAMES:
        data = sections[name]; pad = (-off) % 64
        payload += b"\0" * pad; off += pad
        table.append((off, len(data))); payload += data; off += len(data)
    head = bytearray(B.MAGIC + struct.pack(">II", len(table), 0))
    for o, s in table: head += struct.pack(">II", o, s)
    head += b"\0" * (B.HEADER_BYTES - len(head))
    blob = bytes(head) + bytes(payload)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "weights.bin").write_bytes(blob)
    man = {"schema": "tensor64-e2e-decoder-weights-v1", "blob_sha256": sha256(blob), "blob_bytes": len(blob),
           "checkpoint_sha256": "synthetic-gaussian-seed-%d" % a.seed, "checkpoint_step": 0,
           "arch_config": {"synthetic": True, "ffn": B.F, "loops": B.LOOPS, "seed": a.seed},
           "synthetic_weights": True, "scale_format": "BE signed Q0.15 = round(fp32_scale*32768)"}
    (a.output / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"blob": str(a.output / "weights.bin"), "sha256": man["blob_sha256"], "bytes": len(blob)}, indent=1))


if __name__ == "__main__":
    main()
