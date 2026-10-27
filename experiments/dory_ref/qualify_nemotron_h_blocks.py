#!/usr/bin/env python3
"""Qualify CPU input-gradient paths through tiny Nemotron-H blocks.

The default run exercises pure-PyTorch Mamba-2, the stock 3-D-weight MoE, and
attention on CPU. ``--nf4-experts --device cuda`` replaces the routed expert
matrices with one bitsandbytes Linear4bit(NF4) per expert projection and checks
the same forward/input-gradient contract on a CUDA device.
"""
from __future__ import annotations

import argparse
import json
import platform
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from subset_vocab_healing import write_json_new


class Linear4bitExpertBank(nn.Module):
    """Expose Nemotron-H's stacked 3-D expert weights as Linear4bit modules."""

    def __init__(self, source: nn.Module, device: torch.device, compute_dtype: torch.dtype):
        super().__init__()
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise RuntimeError("--nf4-experts needs bitsandbytes on the CUDA host") from exc
        self.num_experts = int(source.num_experts)
        self.hidden_dim = int(source.hidden_dim)
        self.intermediate_dim = int(source.intermediate_dim)
        self.act_fn = source.act_fn
        up_layers: list[nn.Module] = []
        down_layers: list[nn.Module] = []

        def make_linear(weight: torch.Tensor) -> nn.Module:
            weight_cpu = weight.detach().to(device="cpu").contiguous()
            layer = bnb.nn.Linear4bit(
                input_features=int(weight_cpu.shape[1]),
                output_features=int(weight_cpu.shape[0]),
                bias=False,
                compute_dtype=compute_dtype,
                compress_statistics=True,
                quant_type="nf4",
            )
            layer.weight = bnb.nn.Params4bit(
                weight_cpu,
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
            )
            # Params4bit performs quantization on the move to CUDA.
            return layer.to(device)

        for expert in range(self.num_experts):
            up_layers.append(make_linear(source.up_proj[expert]))
            down_layers.append(make_linear(source.down_proj[expert]))
        self.up_proj = nn.ModuleList(up_layers)
        self.down_proj = nn.ModuleList(down_layers)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        final = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
        expert_mask = expert_mask.permute(2, 1, 0)
        for expert_idx in range(self.num_experts):
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            if token_idx.numel() == 0:
                continue
            values = hidden_states[token_idx]
            values = self.act_fn(self.up_proj[expert_idx](values))
            values = self.down_proj[expert_idx](values)
            values = values * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, values.to(final.dtype))
        return final.to(hidden_states.dtype)


def tiny_config(layer_type: str):
    from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

    return NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        layers_block_type=[layer_type],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        attention_dropout=0.0,
        ssm_state_size=4,
        mamba_num_heads=4,
        mamba_head_dim=16,
        n_groups=2,
        conv_kernel=3,
        expand=2,
        chunk_size=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        moe_intermediate_size=48,
        moe_shared_expert_intermediate_size=32,
        n_group=1,
        topk_group=1,
        use_cache=False,
    )


def qualify_block(layer_type: str, device: torch.device, seq_len: int,
                  nf4_experts: bool, dtype: torch.dtype) -> dict[str, Any]:
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHBlock

    config = tiny_config(layer_type)
    # Avoid fused attention choices so this probe exercises the model's ordinary
    # PyTorch attention route consistently across CPU and CUDA.
    config._attn_implementation = "eager"
    block = NemotronHBlock(config, 0).to(device=device, dtype=dtype).eval()
    if nf4_experts and layer_type == "moe":
        block.mixer.experts = Linear4bitExpertBank(block.mixer.experts, device, dtype)
    for parameter in block.parameters():
        parameter.requires_grad_(False)

    torch.manual_seed(6403)
    hidden = torch.randn((1, seq_len, config.hidden_size), device=device, dtype=dtype, requires_grad=True)
    if layer_type == "linear_attention":
        # Nemotron-H Mamba uses this mask only to zero padded sequence positions.
        attention_mask = torch.ones((1, seq_len), device=device, dtype=torch.bool)
    elif layer_type == "full_attention":
        attention_mask = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=dtype)
        future = torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)
        attention_mask[0, 0].masked_fill_(future, torch.finfo(dtype).min)
    else:
        attention_mask = None
    positions = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
    output = block(hidden, attention_mask=attention_mask, position_ids=positions, use_cache=False)
    if not isinstance(output, torch.Tensor) or output.shape != hidden.shape:
        raise RuntimeError(f"{layer_type} returned shape {getattr(output, 'shape', None)}")
    loss = output.float().square().mean()
    loss.backward()
    grad = hidden.grad
    if grad is None or not torch.isfinite(grad).all() or float(grad.norm()) <= 0:
        raise RuntimeError(f"{layer_type} input gradient is missing, non-finite, or zero")
    return {
        "block": layer_type,
        "device": str(device),
        "dtype": str(dtype).removeprefix("torch."),
        "nf4_experts": bool(nf4_experts and layer_type == "moe"),
        "output_shape": list(output.shape),
        "output_finite": bool(torch.isfinite(output).all()),
        "input_grad_norm": float(grad.norm()),
        "input_grad_finite": bool(torch.isfinite(grad).all()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seq-len", type=int, default=5)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--nf4-experts", action="store_true",
                        help="CUDA-only: replace the tiny MoE's 3-D routed weights with NF4 Linear4bit modules")
    parser.add_argument("--out", help="optional JSON report path; existing files are never overwritten")
    args = parser.parse_args(argv)
    if args.seq_len < 2:
        parser.error("--seq-len must be at least 2")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was selected but torch.cuda.is_available() is false")
    if args.nf4_experts and device.type != "cuda":
        parser.error("--nf4-experts requires --device cuda; the default CPU path qualifies stock PyTorch experts")
    dtype = {"float32": torch.float32, "float16": torch.float16,
             "bfloat16": torch.bfloat16}[args.dtype]
    if device.type == "cpu" and dtype == torch.float16:
        parser.error("CPU float16 kernels are not portable; use float32 or bfloat16")
    reports = [
        qualify_block(name, device, args.seq_len,
                      nf4_experts=args.nf4_experts and name == "moe", dtype=dtype)
        for name in ("linear_attention", "moe", "full_attention")
    ]
    result = {
        "schema": "t64-nemotron-h-block-qualification-v1",
        "status": "passed",
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "device": args.device,
        "transformers": __import__("transformers").__version__,
        "torch": torch.__version__,
        "reports": reports,
    }
    if args.out:
        write_json_new(args.out, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
