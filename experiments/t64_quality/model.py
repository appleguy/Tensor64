"""T64-Q1 Model Architecture and Quantization-Aware Training (QAT).

Target: Quality-first variant runnable on real N64 (~1 tok/s target, 32.4M INT4 params).
Architecture:
- Decoder-only Transformer
- d_model: 512
- Layers: 10
- Attention: 8 query heads / 2 KV heads (GQA), head_dim 64
- RoPE rotary position embeddings
- RMSNorm pre-norm (no biases)
- SwiGLU FFN hidden: 1408
- Vocab: 8192, tied embedding and lm_head
- Context window: 512
- QAT: Symmetric INT4 tile fake-quantization (8-row x 64-col tiles, matching b1_q14 format)
- Simulated N64 eval: INT8 KV-cache + INT16 Q-format activation rounding
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class T64Q1Config:
    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    ffn_hidden: int = 1408
    max_seq_len: int = 512
    rope_base: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True


def fake_quantize_tile_int4(w: torch.Tensor, tile_rows: int = 8, tile_cols: int = 64,
                            *, scale_mode: str = "fp32", stats=None, bits: int = 4) -> torch.Tensor:
    """Fake-quantize a 2D weight matrix using INT4/INT3 symmetric quantization per 8x64 tile.

    Matches the Tensor64 b1_q14 tile format contract:
    - Code range: [-8, 7] (INT4) or [-4, 3] (INT3) signed
    - Scale per 8-row x 64-column tile: scale = max(|tile|) / qmax
    - Opt-in q15: keep those codes, dequantize with the stored Q0.15 scale.
    - Straight-Through Estimator (STE) for gradient backpropagation.
    """
    if scale_mode not in ("fp32", "q15"):
        raise ValueError("scale_mode must be fp32 or q15")
    if bits not in (3, 4):
        raise ValueError("bits must be 3 or 4")
    qmax = 7.0 if bits == 4 else 3.0
    qmin = -8.0 if bits == 4 else -4.0
    rows, cols = w.shape
    assert rows % tile_rows == 0, f"rows {rows} not divisible by tile_rows {tile_rows}"
    if cols % tile_cols:
        # A partial last tile is stored zero-padded to a full tile, so its scale is the max over the real
        # columns; quantize the padded matrix and crop (e.g. 672-wide MoE/shared FFN down_proj, 10.5 tiles).
        pad = tile_cols - cols % tile_cols
        return fake_quantize_tile_int4(F.pad(w, (0, pad)), tile_rows, tile_cols,
                                       scale_mode=scale_mode, stats=stats, bits=bits)[:, :cols]

    # Reshape into tiles: (num_row_tiles, tile_rows, num_col_tiles, tile_cols)
    num_row_tiles = rows // tile_rows
    num_col_tiles = cols // tile_cols
    source = w.float() if scale_mode == "q15" else w
    w_tiles = source.view(num_row_tiles, tile_rows, num_col_tiles, tile_cols).permute(0, 2, 1, 3)

    # Compute max absolute value per (tile_rows x tile_cols) tile
    max_val = w_tiles.abs().amax(dim=(-2, -1), keepdim=True)
    scales = torch.clamp(max_val / qmax, min=1e-8)

    # Quantize to [qmin, qmax]
    codes = torch.clamp(torch.round(w_tiles / scales), qmin, qmax)
    if scale_mode == "q15":
        from experiments.t64_quality.qat_scales import q15_tile_scale
        w_quant = codes * q15_tile_scale(scales, stats=stats)
        # Exact deployed values in forward; identity STE without cancellation.
        w_ste = w_quant.detach() + (w_tiles - w_tiles.detach())
        return w_ste.permute(0, 2, 1, 3).contiguous().view(rows, cols)
    w_quant = codes * scales

    # STE backprop
    w_ste = w_tiles + (w_quant - w_tiles).detach()
    return w_ste.permute(0, 2, 1, 3).contiguous().view(rows, cols)


def simulate_int8_kv(tensor: torch.Tensor) -> torch.Tensor:
    """Simulate INT8 symmetric per-token quantization on KV cache tensors.
    
    Tensor shape: (batch, n_kv_heads, seq_len, head_dim)
    Quantizes along head_dim to [-128, 127].
    """
    scales = torch.clamp(tensor.abs().amax(dim=-1, keepdim=True) / 127.0, min=1e-8)
    codes = torch.clamp(torch.round(tensor / scales), -128.0, 127.0)
    return codes * scales


def simulate_int16_act(tensor: torch.Tensor) -> torch.Tensor:
    """Simulate N64 Q-format INT16 activation rounding (+-8191 dynamic range)."""
    max_val = tensor.abs().amax(dim=-1, keepdim=True)
    scales = torch.clamp(max_val / 8191.0, min=1e-8)
    codes = torch.clamp(torch.round(tensor / scales), -8191.0, 8191.0)
    return codes * scales


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        normed = x * torch.rsqrt(variance + self.eps)
        return normed * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 512, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len = max_seq_len

        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len:
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos(), emb.sin()
        return self.cos_cached[:seq_len].to(device), self.sin_cached[:seq_len].to(device)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: (batch, n_heads, seq_len, head_dim)
    # cos, sin: (seq_len, head_dim) -> (1, 1, seq_len, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class T64Q1Attention(nn.Module):
    def __init__(self, config: T64Q1Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.d_model = config.d_model
        self.num_kv_groups = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        qat_enabled: bool = False,
        simulate_n64: bool = False,
        is_causal: bool = True,
    ) -> torch.Tensor:
        b, s, _ = x.shape

        q_w = fake_quantize_tile_int4(self.q_proj.weight) if qat_enabled else self.q_proj.weight
        k_w = fake_quantize_tile_int4(self.k_proj.weight) if qat_enabled else self.k_proj.weight
        v_w = fake_quantize_tile_int4(self.v_proj.weight) if qat_enabled else self.v_proj.weight
        o_w = fake_quantize_tile_int4(self.o_proj.weight) if qat_enabled else self.o_proj.weight

        q = F.linear(x, q_w).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.linear(x, k_w).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = F.linear(x, v_w).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if simulate_n64:
            k = simulate_int8_kv(k)
            v = simulate_int8_kv(v)

        # GQA repeat KV
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        # FlashAttention / SDPA
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, s, -1)

        out = F.linear(attn_out, o_w)
        if simulate_n64:
            out = simulate_int16_act(out)
        return out


class T64Q1MLP(nn.Module):
    def __init__(self, config: T64Q1Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(config.ffn_hidden, config.d_model, bias=False)

    def forward(self, x: torch.Tensor, qat_enabled: bool = False, simulate_n64: bool = False) -> torch.Tensor:
        g_w = fake_quantize_tile_int4(self.gate_proj.weight) if qat_enabled else self.gate_proj.weight
        u_w = fake_quantize_tile_int4(self.up_proj.weight) if qat_enabled else self.up_proj.weight
        d_w = fake_quantize_tile_int4(self.down_proj.weight) if qat_enabled else self.down_proj.weight

        gate = F.silu(F.linear(x, g_w))
        up = F.linear(x, u_w)
        hidden = gate * up
        if simulate_n64:
            hidden = simulate_int16_act(hidden)

        out = F.linear(hidden, d_w)
        if simulate_n64:
            out = simulate_int16_act(out)
        return out


class T64Q1Block(nn.Module):
    def __init__(self, config: T64Q1Config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = T64Q1Attention(config)
        self.post_attention_layernorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = T64Q1MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        qat_enabled: bool = False,
        simulate_n64: bool = False,
        is_causal: bool = True,
    ) -> torch.Tensor:
        # Pre-norm attention residual
        normed_1 = self.input_layernorm(x)
        attn_out = self.attn(
            normed_1,
            cos,
            sin,
            qat_enabled=qat_enabled,
            simulate_n64=simulate_n64,
            is_causal=is_causal,
        )
        x = x + attn_out

        # Pre-norm MLP residual
        normed_2 = self.post_attention_layernorm(x)
        mlp_out = self.mlp(
            normed_2,
            qat_enabled=qat_enabled,
            simulate_n64=simulate_n64,
        )
        x = x + mlp_out
        return x


class T64Q1LMHeadModel(nn.Module):
    def __init__(self, config: Optional[T64Q1Config] = None):
        super().__init__()
        if config is None:
            config = T64Q1Config()
        self.config = config

        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(
            dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            base=config.rope_base,
        )
        self.layers = nn.ModuleList([T64Q1Block(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        self.qat_enabled = False
        self.simulate_n64 = False

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if "weight" in name:
                if "embedding" in name:
                    nn.init.normal_(p, mean=0.0, std=0.02)
                elif "layernorm" in name or "final_norm" in name:
                    pass  # Initialized to ones in RMSNorm
                else:
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * self.config.n_layers))

    def enable_qat(self, enabled: bool = True):
        self.qat_enabled = enabled

    def enable_simulate_n64(self, enabled: bool = True):
        self.simulate_n64 = enabled

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, s = input_ids.shape
        cos, sin = self.rope(s, input_ids.device)

        # Embedding with optional tile fake-quantization
        emb_w = fake_quantize_tile_int4(self.embedding.weight) if self.qat_enabled else self.embedding.weight
        x = F.embedding(input_ids, emb_w)

        for layer in self.layers:
            x = layer(
                x,
                cos,
                sin,
                qat_enabled=self.qat_enabled,
                simulate_n64=self.simulate_n64,
                is_causal=is_causal,
            )

        x = self.final_norm(x)
        if self.simulate_n64:
            x = simulate_int16_act(x)

        # Tied lm_head
        logits = F.linear(x, emb_w)

        loss = None
        if labels is not None:
            if labels.shape == logits.shape[:2]:
                # Labels are already target-aligned (e.g. y = tokens[1:])
                loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), labels.view(-1))
            else:
                # Labels need standard next-token shifting
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = F.cross_entropy(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = 0,
        sample: bool = True,
    ) -> torch.Tensor:
        self.eval()
        curr = input_ids
        for _ in range(max_new_tokens):
            idx_cond = curr if curr.size(1) <= self.config.max_seq_len else curr[:, -self.config.max_seq_len :]
            logits, _ = self(idx_cond)
            next_token_logits = logits[:, -1, :]

            if not sample or temperature == 0.0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                next_token_logits = next_token_logits / max(temperature, 1e-5)
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_token_logits = next_token_logits.masked_fill(indices_to_remove, -float("Inf"))
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            curr = torch.cat((curr, next_token), dim=1)
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
        return curr


def count_parameters(model: nn.Module) -> dict:
    """Print exact parameter breakdown and total count."""
    unique_params = set()
    breakdown = {}
    total = 0

    for name, param in model.named_parameters():
        if param in unique_params:
            continue
        unique_params.add(param)
        count = param.numel()
        total += count
        prefix = name.split(".")[0]
        breakdown[prefix] = breakdown.get(prefix, 0) + count

    print(f"--- T64-Q1 Parameter Count Breakdown ---")
    for k, v in breakdown.items():
        print(f"  {k:20s}: {v:,} params")
    print(f"Total Unique Parameters: {total:,} ({total / 1e6:.2f}M)")
    return {"breakdown": breakdown, "total": total}


if __name__ == "__main__":
    cfg = T64Q1Config()
    model = T64Q1LMHeadModel(cfg)
    counts = count_parameters(model)
    print("Exact total:", counts["total"])
