#!/usr/bin/env python3
"""Export T64-Q1 PyTorch checkpoint to N64 cart pack format (T64Q1PAK).

Pack Structure (big-endian):
  - Header (256 B): magic 'T64Q1PAK', version, vocab (8192), d_model (512),
    n_layers (10), n_heads (8), n_kv_heads (2), head_dim (64), ffn_hidden (1408),
    max_seq_len (512), n_resident_layers (2), section offsets, sha256 checksum.
  - Tokenizer asset: frozen byte-level BPE vocabulary asset (T64TOK1).
  - Prompts table: standard test prompts with token IDs.
  - Float Norms: input/post RMSNorm weights for 10 layers (20 * 512 floats) + final_norm (512 floats).
  - Resident Weights (RDRAM):
    - Tied embedding / lm_head: [8192, 512] in b1_q14 format (2.11 MB).
    - Leading layers (e.g. Layer 0, Layer 1): 7 matrices each in b1_q14 format (~2.84 MB).
  - Streamed Weights (ROM -> RDRAM via PI DMA double-buffered slabs):
    - Remaining layers (Layer 2..9): 7 matrices each in layer-major streaming order,
      partitioned into 64 KiB slabs. Target streamed bytes <= 12 MB/token.

b1_q14 Tile Format:
  - 8-row x 64-col tiles.
  - INT4 codes packed into rsp_gemv_i4v rows-in-lanes block layout:
    16 vectors x 8 lanes (256 bytes per tile).
    Lane r of vector j packs columns 4j..4j+3 of row r.
    Unsigned code u = code_signed + 8 in [0..15].
  - Metadata per tile:
    int16_t q_scale (Q14 scale), int16_t exponent (base-2 exponent).
    scale_float = q_scale * 2^(exponent - 14).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np

MAGIC = b"T64Q1PAK"
VERSION = 1
HEADER_SIZE = 256
SLAB_BYTES = 64 * 1024  # 64 KiB

VOCAB_SIZE = 8192
D_MODEL = 512
N_LAYERS = 10
N_HEADS = 8
N_KV_HEADS = 2
HEAD_DIM = 64
FFN_HIDDEN = 1408
MAX_SEQ_LEN = 512
DEFAULT_RESIDENT_LAYERS = 2

PROMPTS = [
    "Once upon a time, there was a little girl named Lily.",
    "The Earth orbits around the Sun because",
    "User: How can I build a wooden toy box?\nAssistant:",
]

# Layer matrix ordering for forward pass execution
LAYER_MAT_NAMES = [
    "attn.q_proj",
    "attn.k_proj",
    "attn.v_proj",
    "attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


def quantize_tile_int4(w_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize weight matrix to b1_q14 format.
    
    Returns:
      packed_codes: bytes in rsp_gemv_i4v block layout
      scales_q14: np.ndarray of int16 Q14 scales [num_row_tiles, num_col_tiles]
      exponents: np.ndarray of int16 exponents [num_row_tiles, num_col_tiles]
    """
    rows, cols = w_np.shape
    assert rows % 8 == 0, f"rows {rows} not divisible by 8"
    assert cols % 64 == 0, f"cols {cols} not divisible by 64"
    
    num_row_tiles = rows // 8
    num_col_tiles = cols // 64
    
    # Reshape into tiles: (num_row_tiles, 8, num_col_tiles, 64)
    tiles = w_np.reshape(num_row_tiles, 8, num_col_tiles, 64).swapaxes(1, 2)
    # tiles shape: (num_row_tiles, num_col_tiles, 8, 64)
    
    max_val = np.maximum(np.abs(tiles).max(axis=(2, 3)), 1e-8)
    scales_float = max_val / 7.0
    
    # Quantize to [-8, 7]
    scales_exp = scales_float[:, :, None, None]
    codes_signed = np.clip(np.round(tiles / scales_exp), -8.0, 7.0).astype(np.int8)
    codes_unsigned = (codes_signed + 8).astype(np.uint8)  # [0..15]
    
    # Convert scales to Q14 with exponent
    # e = floor(log2(scale))
    exponents = np.floor(np.log2(scales_float)).astype(np.int16)
    # q_scale = round(scale * 2^(14 - e))
    scales_q14 = np.clip(
        np.round(scales_float * np.power(2.0, (14 - exponents).astype(np.float64))),
        -32768, 32767
    ).astype(np.int16)
    
    # Pack codes into rsp_gemv_i4v block format:
    # Per group g (0..num_col_tiles-1), per block b (0..num_row_tiles-1):
    # 16 vectors (j=0..15), 8 lanes (r=0..7):
    # Lane r of vector j holds u16: columns 4j..4j+3 of row r.
    # Group-major layout: group g, block b, vector j, lane r.
    g_arr = codes_unsigned.transpose(1, 0, 2, 3)  # (col_tiles, row_tiles, 8, 64)
    g_arr = g_arr.reshape(num_col_tiles, num_row_tiles, 8, 16, 4)  # grp, blk, r, j, k
    
    # val = u[0] | (u[1] << 4) | (u[2] << 8) | (u[3] << 12)
    words = (
        g_arr[..., 0].astype(np.uint16) |
        (g_arr[..., 1].astype(np.uint16) << 4) |
        (g_arr[..., 2].astype(np.uint16) << 8) |
        (g_arr[..., 3].astype(np.uint16) << 12)
    )  # shape: (grp, blk, r, j)
    
    # Transpose to (grp, blk, j, r) and convert to big-endian uint16
    packed_words = words.transpose(0, 1, 3, 2).astype(">u2")
    packed_bytes = packed_words.tobytes()
    
    return packed_bytes, scales_q14, exponents


def pack_b1_q14_tensor(w_np: np.ndarray) -> bytes:
    """Pack a single tensor into b1_q14 bytes: packed_codes + metadata."""
    packed_codes, scales_q14, exponents = quantize_tile_int4(w_np)
    # Metadata: per group, per block: int16 q_scale, int16 exponent
    # Stored group-major: (col_tiles, row_tiles)
    scales_meta = np.stack([scales_q14.T, exponents.T], axis=-1).astype(">i2")
    return packed_codes + scales_meta.tobytes()


def build_prompts_table(tokenizer, prompts: list[str]) -> bytes:
    """Build binary prompt table matching N64 decoder format."""
    out = bytearray()
    record_struct = struct.Struct(">48sII")  # label (48), n_tokens (4), pad (4)
    for p in prompts:
        if hasattr(tokenizer, "encode"):
            enc = tokenizer.encode(p)
            ids = enc.ids if hasattr(enc, "ids") else enc
        else:
            ids = [int(x) for x in p.split()]
        
        label = p.encode("utf-8")[:47].ljust(48, b"\0")
        rec_hdr = record_struct.pack(label, len(ids), 0)
        # Pad token IDs to 64 ints
        pad_ids = list(ids) + [0] * (64 - len(ids))
        token_bytes = struct.pack(f">{len(pad_ids)}I", *pad_ids)
        out.extend(rec_hdr + token_bytes)
    return bytes(out)


def export_pack(
    checkpoint_path: Path,
    tokenizer_path: Path,
    output_path: Path,
    n_resident_layers: int = DEFAULT_RESIDENT_LAYERS,
) -> None:
    import sys
    exp_dir = Path(__file__).resolve().parent
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))
    repo_root = exp_dir.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    print(f"Loading checkpoint from {checkpoint_path}...")
    import torch
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model"]
    
    # 1. Tokenizer Asset
    print(f"Loading tokenizer from {tokenizer_path}...")
    
    asset_candidates = [
        tokenizer_path.with_name("tokenizer.asset"),
        tokenizer_path.parent.parent / "tokenizer.asset",
        repo_root / "experiments" / "t64_quality" / "tokenizer.asset",
    ]
    tokenizer_bytes = None
    for cand in asset_candidates:
        if cand.exists():
            tokenizer_bytes = cand.read_bytes()
            print(f"Loaded existing tokenizer asset from {cand}")
            break
    if tokenizer_bytes is None:
        from benchmarks.n64.generate_tokenizer_asset import build_asset
        tokenizer_bytes = build_asset(tokenizer_path)
    print(f"Tokenizer asset size: {len(tokenizer_bytes):,} bytes")
    
    # 2. Prompts Table
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    prompts_bytes = build_prompts_table(tok, PROMPTS)
    print(f"Prompts table size: {len(prompts_bytes):,} bytes ({len(PROMPTS)} prompts)")
    
    # 3. Norms Buffer (FP32 big-endian)
    # Per layer: input_layernorm (512), post_attention_layernorm (512).
    # Followed by final_norm (512).
    norms_arr = []
    for l in range(N_LAYERS):
        in_norm = state_dict[f"layers.{l}.input_layernorm.weight"].float().numpy()
        post_norm = state_dict[f"layers.{l}.post_attention_layernorm.weight"].float().numpy()
        norms_arr.extend([in_norm, post_norm])
    final_norm = state_dict["final_norm.weight"].float().numpy()
    norms_arr.append(final_norm)
    norms_bytes = np.concatenate(norms_arr).astype(">f4").tobytes()
    print(f"Norms size: {len(norms_bytes):,} bytes ({len(norms_arr)} vectors of 512 floats)")
    
    # 4. Resident Weights: Embedding / LM Head + Leading Layers
    print(f"Quantizing resident embedding / head...")
    emb_w = state_dict["embedding.weight"].float().numpy()
    emb_bytes = pack_b1_q14_tensor(emb_w)
    print(f"Embedding b1_q14 size: {len(emb_bytes):,} bytes")
    
    resident_layers_bytes = bytearray()
    streamed_layers_bytes = bytearray()
    
    for l in range(N_LAYERS):
        is_resident = l < n_resident_layers
        target_buf = resident_layers_bytes if is_resident else streamed_layers_bytes
        layer_start_offset = len(target_buf)
        
        print(f"Packing Layer {l:2d} ({'RESIDENT' if is_resident else 'STREAMED'})...")
        for mat_name in LAYER_MAT_NAMES:
            w_key = f"layers.{l}.{mat_name}.weight"
            w = state_dict[w_key].float().numpy()
            packed = pack_b1_q14_tensor(w)
            target_buf.extend(packed)
        
        layer_bytes = len(target_buf) - layer_start_offset
        print(f"  Layer {l:2d} packed size: {layer_bytes:,} bytes")
    
    resident_weights_bytes = emb_bytes + bytes(resident_layers_bytes)
    streamed_weights_bytes = bytes(streamed_layers_bytes)
    
    # Pad streamed section to 64 KiB slabs
    pad_len = (-len(streamed_weights_bytes)) % SLAB_BYTES
    if pad_len:
        streamed_weights_bytes += b"\0" * pad_len
    
    streamed_slabs = len(streamed_weights_bytes) // SLAB_BYTES
    print(f"\nResident weights total: {len(resident_weights_bytes):,} bytes ({len(resident_weights_bytes)/1024/1024:.2f} MB)")
    print(f"Streamed weights total: {len(streamed_weights_bytes):,} bytes ({len(streamed_weights_bytes)/1024/1024:.2f} MB, {streamed_slabs} slabs)")
    
    # 5. Assemble Cart Pack File
    # Layout: Header (256 B) | Tokenizer Asset | Prompts Table | Norms | Resident | Streamed
    header_pad = 256
    tok_offset = header_pad
    prompts_offset = tok_offset + len(tokenizer_bytes)
    norms_offset = prompts_offset + len(prompts_bytes)
    res_offset = (norms_offset + len(norms_bytes) + 15) & ~15  # 16-byte align
    stream_offset = (res_offset + len(resident_weights_bytes) + 15) & ~15
    
    total_file_size = stream_offset + len(streamed_weights_bytes)
    
    # Compute sha256 of all payload data
    hasher = hashlib.sha256()
    hasher.update(tokenizer_bytes)
    hasher.update(prompts_bytes)
    hasher.update(norms_bytes)
    hasher.update(resident_weights_bytes)
    hasher.update(streamed_weights_bytes)
    data_hash = hasher.digest()
    
    # Pack Header (256 B)
    # Format:
    # 8s: MAGIC ("T64Q1PAK")
    # I: VERSION (1)
    # I: total_file_size
    # I: VOCAB_SIZE (8192)
    # I: D_MODEL (512)
    # I: N_LAYERS (10)
    # I: N_HEADS (8)
    # I: N_KV_HEADS (2)
    # I: HEAD_DIM (64)
    # I: FFN_HIDDEN (1408)
    # I: MAX_SEQ_LEN (512)
    # I: n_resident_layers (2)
    # I: tok_offset
    # I: tok_len
    # I: prompts_offset
    # I: prompts_len
    # I: norms_offset
    # I: norms_len
    # I: res_offset
    # I: res_len
    # I: stream_offset
    # I: stream_len
    # I: stream_slabs
    # 32s: sha256 hash
    hdr_prefix = struct.pack(
        ">8s22I32s",
        MAGIC,
        VERSION,
        total_file_size,
        VOCAB_SIZE,
        D_MODEL,
        N_LAYERS,
        N_HEADS,
        N_KV_HEADS,
        HEAD_DIM,
        FFN_HIDDEN,
        MAX_SEQ_LEN,
        n_resident_layers,
        tok_offset,
        len(tokenizer_bytes),
        prompts_offset,
        len(prompts_bytes),
        norms_offset,
        len(norms_bytes),
        res_offset,
        len(resident_weights_bytes),
        stream_offset,
        len(streamed_weights_bytes),
        streamed_slabs,
        data_hash,
    )
    header = hdr_prefix.ljust(HEADER_SIZE, b"\0")
    assert len(header) == HEADER_SIZE
    
    pack_data = bytearray()
    pack_data.extend(header)
    pack_data.extend(tokenizer_bytes)
    pack_data.extend(prompts_bytes)
    pack_data.extend(norms_bytes)
    if len(pack_data) < res_offset:
        pack_data.extend(b"\0" * (res_offset - len(pack_data)))
    pack_data.extend(resident_weights_bytes)
    if len(pack_data) < stream_offset:
        pack_data.extend(b"\0" * (stream_offset - len(pack_data)))
    pack_data.extend(streamed_weights_bytes)
    
    assert len(pack_data) == total_file_size
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(pack_data)
    
    print(f"\nSuccessfully wrote cart pack to {output_path} ({len(pack_data):,} bytes)")
    print(f"SHA256: {hashlib.sha256(pack_data).hexdigest()}")
    print(f"Summary:")
    print(f"  Streamed bytes per token: {len(streamed_weights_bytes)/(1024*1024):.2f} MB (target <= 12 MB)")
    print(f"  Resident bytes in RDRAM:  {len(resident_weights_bytes)/(1024*1024):.2f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export T64-Q1 checkpoint to N64 cart pack")
    ap.add_argument("--checkpoint", type=Path, required=True, help="PyTorch checkpoint path")
    ap.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json path")
    ap.add_argument("--output", type=Path, required=True, help="Output .pak path")
    ap.add_argument("--resident-layers", type=int, default=DEFAULT_RESIDENT_LAYERS,
                    help=f"Number of leading resident layers (default: {DEFAULT_RESIDENT_LAYERS})")
    args = ap.parse_args()
    export_pack(args.checkpoint, args.tokenizer, args.output, args.resident_layers)


if __name__ == "__main__":
    main()
