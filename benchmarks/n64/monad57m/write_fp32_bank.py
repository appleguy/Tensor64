#!/usr/bin/env python3
"""Monad 57M published BF16 weights -> flat big-endian bf16 stream for fp32_monad.c (embedding, 64 layers, final norm)."""
import sys, struct
from safetensors import safe_open
src, out = sys.argv[1], sys.argv[2]
s = safe_open(src, "pt")
names = ["model.embed_tokens.weight"]
for l in range(64):
    p = "model.layers.%d." % l
    names += [p + n for n in ("input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
              "self_attn.o_proj.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")]
names.append("model.norm.weight")
n = 0
with open(out, "wb") as f:
    for k in names:
        t = s.get_tensor(k).contiguous().view(__import__("torch").int16).numpy().astype(">i2")
        f.write(t.tobytes()); n += t.size * 2
print("bytes", n)
