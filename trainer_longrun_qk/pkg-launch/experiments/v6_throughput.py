"""Time synthetic full-parameter V6 pretraining. No weights or corpus leave the process."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize
import transformers
from transformers import MixtralConfig, MixtralForCausalLM


class ExpertCast(torch.nn.Module):
    """Grouped GEMM does not automatically cast the packed FP32 master weights."""

    def forward(self, weight):
        return weight.bfloat16()


def build(tiny, device, *, vocab_size=32000, bos_token_id=0):
    config = MixtralConfig(
        vocab_size=256 if tiny else vocab_size, hidden_size=128 if tiny else 768,
        intermediate_size=64 if tiny else 512, num_hidden_layers=2 if tiny else 12,
        num_attention_heads=2 if tiny else 12, num_key_value_heads=1 if tiny else 4,
        head_dim=64, num_local_experts=24, num_experts_per_tok=4,
        hidden_act="silu", rms_norm_eps=1e-5, rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        max_position_embeddings=2048, sliding_window=None, use_cache=False,
        tie_word_embeddings=True, router_aux_loss_coef=0.01, bos_token_id=bos_token_id, eos_token_id=1,
        attn_implementation="sdpa", experts_implementation="grouped_mm",
    )
    model = MixtralForCausalLM(config).to(device).train()
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert config._experts_implementation == "grouped_mm"
    assert config._attn_implementation == "sdpa"
    for layer in model.model.layers:
        for field in ("gate_up_proj", "down_proj"):
            parametrize.register_parametrization(layer.mlp.experts, field, ExpertCast(), unsafe=True)
    assert all(p.requires_grad and p.dtype == torch.float32 for p in model.parameters())
    return model


def measure(tiny, micro):
    torch.manual_seed(20261227)
    device = "cpu" if tiny else "cuda"
    length, accum, timed = (32, 2, 1) if tiny else (2048, 128 // micro, 3)
    targets = micro * length * accum
    model = build(tiny, device)
    n = sum(p.numel() for p in model.parameters())
    if not tiny:
        assert n == 383429376 and targets == 262144
    print(f"v6 ready: {n} parameters, {targets} targets per update", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95),
                                  weight_decay=0.1, fused=not tiny)
    # One lookahead token per sequence allows every input position to predict a live target.
    stream = torch.randint(26, model.config.vocab_size,
                           (timed + 1, accum, micro, length + 1), device=device)
    if not tiny:
        torch.cuda.reset_peak_memory_stats()
    def now():
        if not tiny:
            torch.cuda.synchronize()
        return time.perf_counter()

    records = []
    for step, batches in enumerate(stream):
        start = now()
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        aux = torch.zeros_like(total)
        for batch in batches:
            with torch.autocast(device, dtype=torch.bfloat16):
                out = model(batch[:, :-1], use_cache=False, output_router_logits=True)
                ce = F.cross_entropy(out.logits.flatten(0, 1), batch[:, 1:].reshape(-1))
                loss = ce + model.config.router_aux_loss_coef * out.aux_loss
            (loss / accum).backward()
            total += ce.detach() / accum
            aux += out.aux_loss.detach() / accum
            del loss, ce, out
        backward = now()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        end = now()
        rec = dict(step=step + 1, warmup=step == 0, seconds=end - start, ce=total.item(),
                   aux=aux.item(), norm=norm.item(), clip_adamw_s=end - backward,
                   targets_s=targets / (end - start))
        assert all(math.isfinite(v) for v in rec.values())
        print(json.dumps(rec), flush=True)
        records.append(rec)
    allocated = 0 if tiny else torch.cuda.max_memory_allocated()
    reserved = 0 if tiny else torch.cuda.max_memory_reserved()
    assert all(p.grad is not None for p in model.parameters())
    active = [int((p.grad.flatten(1).abs().amax(1) > 0).sum()) for p in model.parameters() if p.ndim == 3]
    assert len(active) == model.config.num_hidden_layers * 2
    if not tiny:
        assert min(active) == 24
    return dict(study="v6.pretraining.full", synthetic=True, device="cpu" if tiny else torch.cuda.get_device_name(),
                job=os.environ.get("SLURM_JOB_ID"), torch=torch.__version__, transformers=transformers.__version__,
                parameters=n, tokens_per_update=targets, micro=micro, accumulation=accum, length=length,
                padding=0, experts=24, top_k=4, last_nonzero_expert_gradients=active,
                optimizer="fused AdamW" if not tiny else "AdamW", lr=6e-4, betas=[0.9, 0.95], decay=0.1,
                precision="BF16 matmuls, FP32 master and moments", warmup_updates=1, measured_updates=timed,
                aux_weight=0.01, clip=1.0, records=records,
                targets_s=timed * targets / sum(r["seconds"] for r in records[1:]),
                max_allocated=allocated, max_reserved=reserved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true", help="CPU integration test only")
    parser.add_argument("--micro", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.tiny and args.out is None:
        parser.error("--out DIR required")
    result = measure(args.tiny, args.micro)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        with (args.out / "throughput.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result))
