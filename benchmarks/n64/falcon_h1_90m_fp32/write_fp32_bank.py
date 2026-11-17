#!/usr/bin/env python3
"""Falcon-H1-Tiny-90M-Instruct published BF16 weights -> flat big-endian bf16 stream for fp32_falcon.c
(embedding, 24 layers in the order of fp32_falcon.c, final norm)."""
import sys
from safetensors import safe_open
import torch
src, out = sys.argv[1], sys.argv[2]
s = safe_open(src, "pt")
names = ["model.embed_tokens.weight"]
for l in range(24):
    p = "model.layers.%d." % l
    names += [p + n for n in ("input_layernorm.weight", "mamba.A_log", "mamba.D", "mamba.conv1d.bias", "mamba.conv1d.weight",
              "mamba.dt_bias", "mamba.in_proj.weight", "mamba.out_proj.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "pre_ff_layernorm.weight", "feed_forward.gate_proj.weight",
              "feed_forward.up_proj.weight", "feed_forward.down_proj.weight")]
names.append("model.final_layernorm.weight")
n = 0
with open(out, "wb") as f:
    for k in names:
        t = s.get_tensor(k).contiguous()
        assert t.dtype == torch.bfloat16, k
        a = t.view(torch.int16).numpy().astype(">i2")
        f.write(a.tobytes()); n += a.size * 2
print("bytes", n)
