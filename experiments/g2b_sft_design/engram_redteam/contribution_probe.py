#!/usr/bin/env python3
"""Read-only CPU checkpoint Engram injection/gate and order-wise NLL ablations.

QAT=q15 uses the trainer's fake-quantized forward, NOT the exported G3 C
bit-exact kernel. The ordinary full path is checked against this hook's full path.
No GPU, training, console or source modification.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.t64_quality.engram_v2 import (
    engram_v2_indices, fake_quant_rows, _fq4,
)
from experiments.t64_quality.t64cs_hybrid import build_model

PAD = 3
MODES = ("full", "without_order2", "without_order3", "without_all")


class EngramAblator:
    def __init__(self, eng, qat: bool) -> None:
        self.eng = eng
        self.qat = qat
        self.mode = "full"
        self.call_stats = []
        self.original_forward = eng.forward

    def forward(self, module, x, input_ids, left_ctx=None, qat=False):
        # Reproduces EngramV2.forward exactly except the deliberate order masking.
        assert module is self.eng
        idx = engram_v2_indices(input_ids, module.orders, module.heads,
                                module.rows, module.sentinel, left_ctx, module.seed)
        slices = []
        for oi in range(len(module.orders)):
            for head in range(module.heads):
                row = F.embedding(idx[oi][head], module.tables[oi * module.heads + head])
                if qat and module.table_bits < 16:
                    row = fake_quant_rows(
                        row, module.table_bits,
                        stored_scale=getattr(module, "qat_scale", "fp32") == "q15")
                elif qat and module.table_bits == 16 and getattr(module, "qat_scale", "fp32") == "q15":
                    row = row.half().float().detach() + (row - row.detach())
                if (self.mode == "without_order2" and oi == 0 or
                    self.mode == "without_order3" and oi == 1):
                    row = torch.zeros_like(row)
                slices.append(row)
        mem = torch.cat(slices, dim=-1)
        q = getattr(module, "_qat_quantize", _fq4) if qat else lambda z: z
        k = F.linear(mem, q(module.k_proj.weight))
        v = F.linear(mem, q(module.v_proj.weight))
        gate = torch.sigmoid((module.h_norm(x) * module.k_norm(k)).sum(-1, keepdim=True) * module.scale)
        injected = gate * v
        result = x + injected
        with torch.no_grad():
            rnorm = x.detach().float().norm(dim=-1)
            inorm = injected.detach().float().norm(dim=-1)
            g = gate.detach().float().flatten()
            self.call_stats.append(dict(
                residual_l2_mean=float(rnorm.mean()),
                injection_l2_mean=float(inorm.mean()),
                ratio_of_mean_l2=float(inorm.mean() / rnorm.mean()),
                mean_per_token_ratio=float((inorm / rnorm.clamp_min(1e-9)).mean()),
                gate_mean=float(g.mean()),
                gate_std=float(g.std(unbiased=False)),
                gate_lt_0_1=float((g < 0.1).float().mean()),
                gate_gt_0_9=float((g > 0.9).float().mean()),
                gate_min=float(g.min()), gate_max=float(g.max()),
                v_l2_mean=float(v.detach().float().norm(dim=-1).mean()),
                k_l2_mean=float(k.detach().float().norm(dim=-1).mean()),
            ))
        return result, gate.mean()

    def install(self) -> None:
        self.eng.forward = types.MethodType(self.forward, self.eng)

    def restore(self) -> None:
        self.eng.forward = self.original_forward


def gather_scores(logits: torch.Tensor, batch: list[dict]) -> list[dict]:
    scores = []
    for i, record in enumerate(batch):
        ids = record["ids"]
        start = record["loss_start"]
        n = record["loss_len"]
        assert n >= 1 and start >= 1
        lp = F.log_softmax(logits[i, start - 1:len(ids) - 1].float(), dim=-1)
        tgt = torch.tensor(ids[start:], dtype=torch.long)
        nll = -lp.gather(dim=1, index=tgt.unsqueeze(1))[:, 0]
        assert len(nll) >= n
        scores.append(dict(id=record["id"], answer_nats=float(nll[:n].sum()),
                           answer_tokens=n, eos_nats=float(nll[n:].sum())))
    return scores


def aggregate(scores: list[dict]) -> dict:
    vals = [r["answer_nats"] / r["answer_tokens"] for r in scores]
    return dict(items=len(vals), answer_tokens=sum(r["answer_tokens"] for r in scores),
                mean_item_nll=float(statistics.mean(vals)),
                token_weighted_nll=sum(r["answer_nats"] for r in scores) / sum(r["answer_tokens"] for r in scores),
                mean_eos_nats=float(statistics.mean(r["eos_nats"] for r in scores)))


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("checkpoint", "prepared", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--heldout-count", type=int, default=16)
    ap.add_argument("--dev-count", type=int, default=12)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--float", action="store_true", help="Disable QAT; diagnostic only")
    ap.add_argument("--verify", action="store_true", help="Verify hook is identical to full original")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    start = time.monotonic()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    assert ck["step"] == 21900 and ck["tokens_seen"] == 2870476800
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    apply_qat_bits(int(ck.get("qat_bits", 4)))
    model = build_model(ck["arch_config"]).to("cpu")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    model.enable_qat(not a.float)
    model.set_qat_scale(ck.get("qat_scale", "q15"))
    model.moe_dispatch = "static"
    for block in model.blocks:
        if block.experts is not None:
            block.experts.dispatch_mode = "static"
    print("Loaded",round(time.monotonic()-start,2),"s; qat=",model.qat_enabled,flush=True)
    del ck

    prep = json.loads(a.prepared.read_text())
    jobs = {
        "heldout200_subset": prep["heldout200"][:a.heldout_count],
        "dclm_dev_subset": prep["dclm_dev_eval"][:a.dev_count],
    }
    probe = EngramAblator(model.engram, not a.float)
    if a.verify:
        rec = jobs["heldout200_subset"][0]
        x = torch.tensor([rec["ids"]], dtype=torch.long)
        left = torch.full((1, 2), PAD, dtype=torch.long)
        original = model(x, left_ctx=left)[0].float()
        probe.install()
        probe.mode = "full"
        patched = model(x, left_ctx=left)[0].float()
        delta = float((original - patched).abs().max())
        print("hook-vs-original max|delta|=",delta,flush=True)
        assert delta <= 1e-5, delta
        probe.call_stats.clear()
    else:
        probe.install()

    report = dict(schema="engram-redteam-contribution-v1",
                  inference_mode=("float_unquantized" if a.float else "trainer_q15_fake_quant"),
                  bit_exact_exported_G3=False, checkpoint_step=21900,
                  validation_hook_error=(delta if a.verify else None),
                  datasets={}, notes=[
                    "Read-only model.eval(), left_ctx=PAD as cond_gap_nll scorer.",
                    "Order ablation zeros all four heads of an order before BOTH key and value projections and recomputes the gate.",
                    "In prev_token lookahead the Engram hook runs in all routing passes; injection stats use only the final pass per batch.",
                ])
    for dataset, rows in jobs.items():
        rows = sorted(rows, key=lambda r: len(r["ids"]))
        print("DATASET",dataset,"items",len(rows),flush=True)
        data = {}
        for mode in MODES:
            probe.mode = mode
            model.engram_muted = mode == "without_all"
            scores, stats = [], []
            for start_idx in range(0, len(rows), a.batch):
                batch = rows[start_idx:start_idx + a.batch]
                max_len = max(len(r["ids"]) for r in batch)
                ids = torch.tensor([r["ids"] + [PAD] * (max_len - len(r["ids"]))
                                    for r in batch], dtype=torch.long)
                left = torch.full((len(batch), 2), PAD, dtype=torch.long)
                probe.call_stats.clear()
                logits = model(ids, left_ctx=left)[0]
                scores.extend(gather_scores(logits, batch))
                if probe.call_stats:
                    stats.append(probe.call_stats[-1])
                if (start_idx // a.batch) % 5 == 0:
                    print(f"  {mode} {min(len(rows),start_idx+a.batch)}/{len(rows)}",flush=True)
            v = aggregate(scores)
            v["per_item"] = scores
            if stats:
                v["injection"] = {k: float(statistics.mean(r[k] for r in stats))
                                  for k in stats[0]}
            data[mode] = v
            print(f"  {mode}: mean-item={v['mean_item_nll']:.4f} weighted={v['token_weighted_nll']:.4f}"
                  + (f" ratio={v['injection']['ratio_of_mean_l2']:.3f}, gate={v['injection']['gate_mean']:.3f}" if stats else ""),
                  flush=True)
        base = {r["id"]: r["answer_nats"] / r["answer_tokens"] for r in data["full"]["per_item"]}
        for mode in MODES[1:]:
            delta_nll = {r["id"]: r["answer_nats"] / r["answer_tokens"] - base[r["id"]]
                         for r in data[mode]["per_item"]}
            data[mode]["delta_nll_per_item_mean"] = statistics.mean(delta_nll.values())
            data[mode]["items_nll_worsen"] = sum(x > 0 for x in delta_nll.values())
            data[mode]["items_nll_improve"] = sum(x < 0 for x in delta_nll.values())
            print(f"  DELTA {mode} minus full: {data[mode]['delta_nll_per_item_mean']:+.4f} "
                  f"nats/token; worsen {data[mode]['items_nll_worsen']}/{len(rows)}", flush=True)
        report["datasets"][dataset] = data
        a.output.write_text(json.dumps(report, indent=2)+"\n")
    probe.restore()
    report["runtime_seconds"] = round(time.monotonic() - start, 2)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print("RESULT",a.output,"runtime",report["runtime_seconds"],"s",flush=True)


if __name__ == "__main__":
    main()
