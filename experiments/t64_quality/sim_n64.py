#!/usr/bin/env python3
"""Bit-Level N64 Reference Simulator for T64-Q1.

Implements the exact N64 native integer/fixed-point arithmetic:
- Packed b1_q14 INT4 weights (8x64 tiles, rsp_gemv_i4v block layout, Q14 scales).
- RSP INT4 GEMV simulation: exact integer dot products of unsigned codes u in [0..15]
  with int16 activations, signed compensation: dot_signed = dot - 8 * gsum,
  epilogue tile scaling: y = dot_signed * scale.
- INT16 Q-format activation rounding (+-8191 dynamic range).
- INT8 symmetric per-token KV cache quantization (+-127 dynamic range).
- RMSNorm, RoPE rotary position embeddings, SwiGLU FFN, GQA attention.
- Tied embedding / lm_head greedy argmax generation.
- Verifies exact top-1 token match over 64 steps against the PyTorch SimN64 path.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import struct
import numpy as np

PROMPTS = {
    "story": {
        "text": "Once upon a time, there was a little girl named Lily.",
        "tokens": [980, 922, 259, 556, 13, 564, 347, 259, 769, 1016, 1168, 745, 15],
        "index": 0,
    },
    "factual": {
        "text": "The Earth orbits around the Sun because",
        "tokens": [441, 2449, 363, 4727, 888, 263, 4658, 918],
        "index": 1,
    },
    "instruct": {
        "text": "User: How can I build a wooden toy box?\nAssistant:",
        "tokens": [917, 27, 1163, 401, 342, 1273, 259, 2588, 272, 2309, 2120, 32, 200, 919, 27],
        "index": 2,
    },
}

# Golden 64-step sequence from PyTorch SimN64 path with pilot QAT checkpoint
# Prompt: "Once upon a time, there was a little girl named Lily."
GOLDEN_PROMPT_TOKENS = PROMPTS["story"]["tokens"]
GOLDEN_GENERATED_TOKENS = [
    1290, 646, 468, 282, 888, 263, 15, 571, 561, 285, 336, 3861, 282, 285, 350, 2229,
    7259, 1039, 15, 1065, 263, 282, 285, 1515, 468, 13, 561, 259, 347, 336, 904, 263,
    15, 200, 1740, 347, 13, 874, 800, 282, 1708, 745, 15, 513, 282, 15, 513, 259,
    2047, 15, 2229, 468, 545, 461, 784, 13, 784, 784, 769, 13, 472, 15, 472, 285
]

MAGIC = b"T64Q1PAK"
LAYER_MAT_NAMES = [
    "attn.q_proj",
    "attn.k_proj",
    "attn.v_proj",
    "attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]

LAYER_MAT_SHAPES = {
    "attn.q_proj": (512, 512),
    "attn.k_proj": (128, 512),
    "attn.v_proj": (128, 512),
    "attn.o_proj": (512, 512),
    "mlp.gate_proj": (1408, 512),
    "mlp.up_proj": (1408, 512),
    "mlp.down_proj": (512, 1408),
}


class T64Q1Pack:
    """Reader and decoder for T64Q1PAK binary cart pack."""

    def __init__(self, pack_path: Path):
        self.path = pack_path
        data = pack_path.read_bytes()
        self.data = data
        
        # Parse 256-byte header
        (
            magic,
            self.version,
            self.total_size,
            self.vocab_size,
            self.d_model,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.ffn_hidden,
            self.max_seq_len,
            self.n_resident_layers,
            self.tok_offset,
            self.tok_len,
            self.prompts_offset,
            self.prompts_len,
            self.norms_offset,
            self.norms_len,
            self.res_offset,
            self.res_len,
            self.stream_offset,
            self.stream_len,
            self.stream_slabs,
            self.sha256_hash,
        ) = struct.unpack(">8s22I32s", data[:128])
        
        if magic != MAGIC:
            raise ValueError(f"Invalid pack magic: {magic!r}, expected {MAGIC!r}")
        
        # Parse Norms (FP32 big-endian)
        # 21 vectors of 512 floats
        norms_bytes = data[self.norms_offset : self.norms_offset + self.norms_len]
        all_norms = np.frombuffer(norms_bytes, dtype=">f4").astype(np.float32)
        self.norms = all_norms.reshape(2 * self.n_layers + 1, self.d_model)
        
        # Parse Resident Weights (Embedding + leading layers)
        res_data = data[self.res_offset : self.res_offset + self.res_len]
        self.matrices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        
        cursor = 0
        # Embedding: [8192, 512]
        emb_codes, emb_scales, bytes_read = self._unpack_matrix(res_data, cursor, self.vocab_size, self.d_model)
        self.matrices["embedding.weight"] = (emb_codes, emb_scales)
        cursor += bytes_read
        
        # Resident layers
        for l in range(self.n_resident_layers):
            for name in LAYER_MAT_NAMES:
                rows, cols = LAYER_MAT_SHAPES[name]
                codes, scales, bytes_read = self._unpack_matrix(res_data, cursor, rows, cols)
                self.matrices[f"layers.{l}.{name}"] = (codes, scales)
                cursor += bytes_read
        
        # Streamed layers
        stream_data = data[self.stream_offset : self.stream_offset + self.stream_len]
        stream_cursor = 0
        for l in range(self.n_resident_layers, self.n_layers):
            for name in LAYER_MAT_NAMES:
                rows, cols = LAYER_MAT_SHAPES[name]
                codes, scales, bytes_read = self._unpack_matrix(stream_data, stream_cursor, rows, cols)
                self.matrices[f"layers.{l}.{name}"] = (codes, scales)
                stream_cursor += bytes_read

    def _unpack_matrix(self, buf: bytes, cursor: int, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray, int]:
        num_row_tiles = rows // 8
        num_col_tiles = cols // 64
        code_words_count = num_col_tiles * num_row_tiles * 16 * 8  # 128 uint16 per tile
        code_bytes = code_words_count * 2
        meta_bytes = num_col_tiles * num_row_tiles * 4  # int16 q_scale, int16 exponent per tile
        
        # 1. Unpack codes: group-major (col_tiles, row_tiles, 16, 8) uint16
        codes_raw = np.frombuffer(buf[cursor : cursor + code_bytes], dtype=">u2")
        words = codes_raw.reshape(num_col_tiles, num_row_tiles, 16, 8)
        # words: (grp, blk, j, r) -> transpose to (grp, blk, r, j)
        words = words.transpose(0, 1, 3, 2)
        
        # Unpack 4-bit nibbles: u[0], u[1], u[2], u[3]
        u0 = (words & 0x000F).astype(np.int8)
        u1 = ((words >> 4) & 0x000F).astype(np.int8)
        u2 = ((words >> 8) & 0x000F).astype(np.int8)
        u3 = ((words >> 12) & 0x000F).astype(np.int8)
        
        # Stack along column dim: (grp, blk, r, 16, 4) -> (grp, blk, r, 64)
        nibbles = np.stack([u0, u1, u2, u3], axis=-1).reshape(num_col_tiles, num_row_tiles, 8, 64)
        # Convert unsigned code u in [0..15] back to signed code in [-8..7]: c = u - 8
        codes_signed = (nibbles - 8).astype(np.int8)
        
        # 2. Unpack metadata: (col_tiles, row_tiles, 2) int16: [q_scale, exponent]
        meta_cursor = cursor + code_bytes
        meta_raw = np.frombuffer(buf[meta_cursor : meta_cursor + meta_bytes], dtype=">i2")
        meta = meta_raw.reshape(num_col_tiles, num_row_tiles, 2)
        q_scale = meta[..., 0].astype(np.float64)
        exponent = meta[..., 1].astype(np.float64)
        
        # scale_float = q_scale * 2^(exponent - 14)
        scales_float = (q_scale * np.power(2.0, exponent - 14.0)).astype(np.float32)
        
        # Return codes in (col_tiles, row_tiles, 8, 64) and scales in (col_tiles, row_tiles)
        total_bytes = code_bytes + meta_bytes
        return codes_signed, scales_float, total_bytes


def simulate_int16_act(tensor: np.ndarray) -> np.ndarray:
    """Simulate N64 Q-format INT16 activation rounding (+-8191 dynamic range)."""
    max_val = np.maximum(np.abs(tensor).max(axis=-1, keepdims=True), 1e-8)
    scales = max_val / 8191.0
    codes = np.clip(np.round(tensor / scales), -8191.0, 8191.0)
    return (codes * scales).astype(np.float32)


def simulate_int8_kv(tensor: np.ndarray) -> np.ndarray:
    """Simulate INT8 symmetric per-token quantization on KV cache tensors (+-127)."""
    max_val = np.maximum(np.abs(tensor).max(axis=-1, keepdims=True), 1e-8)
    scales = max_val / 127.0
    codes = np.clip(np.round(tensor / scales), -128.0, 127.0)
    return (codes * scales).astype(np.float32)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm matching model.py."""
    variance = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(variance + eps)
    return (x * inv_rms * weight).astype(np.float32)


def apply_rotary_pos_emb_single(
    q: np.ndarray, k: np.ndarray, pos: int, head_dim: int = 64, base: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Apply rotary position embedding for a single token position."""
    inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    freqs = pos * inv_freq
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb).astype(np.float32)
    sin = np.sin(emb).astype(np.float32)
    
    def rotate_half(v):
        v1 = v[..., : head_dim // 2]
        v2 = v[..., head_dim // 2 :]
        return np.concatenate([-v2, v1], axis=-1)
    
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot.astype(np.float32), k_rot.astype(np.float32)


def rsp_gemv_simulate(
    x: np.ndarray, codes_signed: np.ndarray, scales: np.ndarray, rows: int, cols: int
) -> np.ndarray:
    """Simulate RSP INT4 GEMV kernel with b1_q14 tiles matching rsp_gemv_i4v.S exactly.
    
    codes_signed: (col_tiles, row_tiles, 8, 64) in [-8, 7]
    scales: (col_tiles, row_tiles) float32 tile scale
    x: (cols,) float32 activation
    """
    groups = cols // 64
    max_val = float(np.max(np.abs(x)))
    if max_val < 1e-8:
        max_val = 1e-8
    act_scale = max_val / 8191.0
    inv_scale = 1.0 / act_scale
    
    # Dynamic INT16 activation quantization matching q1_quantize_act
    a_i16 = np.clip(np.round(x * inv_scale), -8191, 8191).astype(np.int32)
    
    out = np.zeros(rows, dtype=np.float32)
    for g in range(groups):
        a_grp = a_i16[g * 64 : (g + 1) * 64]
        # Exact 32-bit integer dot product matching RSP VMUDH/VMADH accumulator
        dot_int = np.dot(codes_signed[g].astype(np.int32), a_grp)
        scaled_tile = dot_int.astype(np.float32) * scales[g][:, None]
        out += scaled_tile.flatten()
    return (out * act_scale).astype(np.float32)


class N64Simulator:
    """Full-model end-to-end N64 decoder simulator."""

    def __init__(self, pack: T64Q1Pack):
        self.pack = pack
        self.d_model = pack.d_model
        self.n_layers = pack.n_layers
        self.n_heads = pack.n_heads
        self.n_kv_heads = pack.n_kv_heads
        self.head_dim = pack.head_dim
        self.ffn_hidden = pack.ffn_hidden
        self.vocab_size = pack.vocab_size
        self.num_kv_groups = self.n_heads // self.n_kv_heads  # 4
        
        # Precompute reconstructed dequantized embedding table for fast lookup / head
        emb_codes, emb_scales = pack.matrices["embedding.weight"]
        # shape: (col_tiles=8, row_tiles=1024, 8, 64)
        emb_tiles = emb_codes.transpose(1, 2, 0, 3) * emb_scales.T[:, None, :, None]
        self.emb_table = emb_tiles.reshape(self.vocab_size, self.d_model).astype(np.float32)
        
        # KV Cache: (n_layers, 2, max_seq_len, n_kv_heads, head_dim)
        self.k_cache = np.zeros((self.n_layers, self.pack.max_seq_len, self.n_kv_heads, self.head_dim), dtype=np.float32)
        self.v_cache = np.zeros((self.n_layers, self.pack.max_seq_len, self.n_kv_heads, self.head_dim), dtype=np.float32)

    def reset_cache(self):
        self.k_cache.fill(0.0)
        self.v_cache.fill(0.0)

    def forward_token(self, token_id: int, pos: int) -> int:
        """Run a single autoregressive step for token_id at position pos."""
        # 1. Embedding lookup
        x = self.emb_table[token_id].copy()
        
        # 2. Iterate layers
        for l in range(self.n_layers):
            # Input layernorm
            normed_1 = rms_norm(x, self.pack.norms[2 * l])
            
            # Attention Projections via RSP GEMV
            q_codes, q_scales = self.pack.matrices[f"layers.{l}.attn.q_proj"]
            k_codes, k_scales = self.pack.matrices[f"layers.{l}.attn.k_proj"]
            v_codes, v_scales = self.pack.matrices[f"layers.{l}.attn.v_proj"]
            o_codes, o_scales = self.pack.matrices[f"layers.{l}.attn.o_proj"]
            
            q = rsp_gemv_simulate(normed_1, q_codes, q_scales, self.n_heads * self.head_dim, self.d_model)
            k = rsp_gemv_simulate(normed_1, k_codes, k_scales, self.n_kv_heads * self.head_dim, self.d_model)
            v = rsp_gemv_simulate(normed_1, v_codes, v_scales, self.n_kv_heads * self.head_dim, self.d_model)
            
            q = q.reshape(self.n_heads, self.head_dim)
            k = k.reshape(self.n_kv_heads, self.head_dim)
            v = v.reshape(self.n_kv_heads, self.head_dim)
            
            # RoPE
            q, k = apply_rotary_pos_emb_single(q, k, pos, self.head_dim)
            
            # INT8 KV Cache simulation
            k = simulate_int8_kv(k)
            v = simulate_int8_kv(v)
            
            self.k_cache[l, pos] = k
            self.v_cache[l, pos] = v
            
            # Multi-head GQA Attention over past tokens (0..pos)
            # q: (8, 64)
            # past k: (pos + 1, 2, 64), past v: (pos + 1, 2, 64)
            attn_out = np.zeros((self.n_heads, self.head_dim), dtype=np.float32)
            seq_len = pos + 1
            scale_factor = 1.0 / math.sqrt(self.head_dim)
            
            for h in range(self.n_heads):
                kv_h = h // self.num_kv_groups  # 2 KV heads
                k_seq = self.k_cache[l, :seq_len, kv_h, :]  # (seq_len, 64)
                v_seq = self.v_cache[l, :seq_len, kv_h, :]  # (seq_len, 64)
                
                q_h = q[h]  # (64,)
                # scores: (seq_len,)
                scores = np.dot(k_seq, q_h) * scale_factor
                max_score = scores.max()
                exp_scores = np.exp(scores - max_score)
                weights = exp_scores / exp_scores.sum()
                
                # Context: sum(weights * v_seq)
                attn_out[h] = np.dot(weights, v_seq)
            
            # Output projection
            attn_flat = attn_out.flatten()
            proj_out = rsp_gemv_simulate(attn_flat, o_codes, o_scales, self.d_model, self.n_heads * self.head_dim)
            proj_out = simulate_int16_act(proj_out)
            
            # Residual 1
            x = x + proj_out
            
            # MLP
            normed_2 = rms_norm(x, self.pack.norms[2 * l + 1])
            g_codes, g_scales = self.pack.matrices[f"layers.{l}.mlp.gate_proj"]
            u_codes, u_scales = self.pack.matrices[f"layers.{l}.mlp.up_proj"]
            d_codes, d_scales = self.pack.matrices[f"layers.{l}.mlp.down_proj"]
            
            gate = rsp_gemv_simulate(normed_2, g_codes, g_scales, self.ffn_hidden, self.d_model)
            up = rsp_gemv_simulate(normed_2, u_codes, u_scales, self.ffn_hidden, self.d_model)
            
            # SiLU(gate) * up
            silu_gate = gate * (1.0 / (1.0 + np.exp(-gate)))
            hidden = simulate_int16_act(silu_gate * up)
            
            # Down projection
            mlp_out = rsp_gemv_simulate(hidden, d_codes, d_scales, self.d_model, self.ffn_hidden)
            mlp_out = simulate_int16_act(mlp_out)
            
            # Residual 2
            x = x + mlp_out
            
        # 3. Final Norm
        final_norm_weight = self.pack.norms[2 * self.n_layers]
        x = simulate_int16_act(rms_norm(x, final_norm_weight))
        
        # 4. Tied LM Head (RSP INT4 GEMV against emb_codes/emb_scales)
        emb_codes, emb_scales = self.pack.matrices["embedding.weight"]
        logits = rsp_gemv_simulate(x, emb_codes, emb_scales, self.vocab_size, self.d_model)
        self.last_logits = logits
        next_token = int(np.argmax(logits))
        return next_token

    def generate(self, prompt_tokens: list[int], max_new_tokens: int = 64) -> list[int]:
        """Greedy autoregressive generation."""
        self.reset_cache()
        curr_tokens = list(prompt_tokens)
        
        # Prefill prompt
        for pos, t in enumerate(prompt_tokens[:-1]):
            _ = self.forward_token(t, pos)
            
        # Decode new tokens
        gen_tokens = []
        last_token = prompt_tokens[-1]
        for step in range(max_new_tokens):
            pos = len(prompt_tokens) - 1 + step
            next_token = self.forward_token(last_token, pos)
            gen_tokens.append(next_token)
            last_token = next_token
            
        return gen_tokens


def verify_sim_n64(pack_path: Path, max_new_tokens: int = 64) -> bool:
    print(f"Loading cart pack {pack_path}...")
    pack = T64Q1Pack(pack_path)
    sim = N64Simulator(pack)
    
    print(f"Running N64 integer simulator on prompt ({len(GOLDEN_PROMPT_TOKENS)} tokens)...")
    gen_tokens = sim.generate(GOLDEN_PROMPT_TOKENS, max_new_tokens=max_new_tokens)
    
    print(f"\nGenerated tokens ({len(gen_tokens)}):")
    print(f"  SimN64:  {gen_tokens}")
    print(f"  Golden:  {GOLDEN_GENERATED_TOKENS[:max_new_tokens]}")
    
    matches = [g == s for g, s in zip(gen_tokens, GOLDEN_GENERATED_TOKENS[:max_new_tokens])]
    match_count = sum(matches)
    total_count = len(matches)
    accuracy = match_count / total_count * 100.0
    
    print(f"\nTop-1 Token Agreement: {match_count}/{total_count} ({accuracy:.1f}%)")
    for idx, (g, s) in enumerate(zip(gen_tokens, GOLDEN_GENERATED_TOKENS[:max_new_tokens])):
        status = "MATCH" if g == s else f"DIFF (sim={s}, gold={g})"
        if idx < 10 or not (g == s):
            print(f"  Step {idx:2d}: Token {g:4d} -> {status}")
            
    passed = (match_count == total_count)
    print(f"\nExact-Match Status: {'PASSED (100% agreement)' if passed else 'FAILED'}")
    return passed


def main() -> None:
    ap = argparse.ArgumentParser(description="Run bit-level N64 simulator for T64-Q1")
    ap.add_argument("--pack", type=Path, default=Path("experiments/t64_quality/t64_q1.pak"),
                    help="Path to t64_q1.pak file")
    ap.add_argument("--steps", type=int, default=64, help="Number of greedy tokens to generate")
    args = ap.parse_args()
    
    success = verify_sim_n64(args.pack, max_new_tokens=args.steps)
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
