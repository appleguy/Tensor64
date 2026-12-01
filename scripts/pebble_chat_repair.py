#!/usr/bin/env python3
"""Repair a published Pebble-*-Chat checkpoint that was SFT'd with a double label shift
(it predicts token t+2; docs/research_notes/2026-12-01_pebble25_chat_checkpoint_eval.md).

Starts FROM THE CHAT WEIGHTS and continues training with the correct next-token objective
(logits[:, i] -> token i+1), loss on assistant tokens only, on the same SFT data
(HuggingFaceTB/smol-smoltalk), README chat format "User: ...\\nAssistant: ...". Short run.
Uses the official modeling code (trust_remote_code) + mamba_ssm Triton path
(use_mem_eff_path False). Reports +1/+2 teacher-forced CE/top-1 on held-out test rows
before and after.

Usage: pebble_chat_repair.py --model DIR --train PARQUET --test PARQUET --out DIR
       [--tokens 50e6] [--lr 3e-4] [--bsz 16] [--seq 512] [--seed 64]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def fmt(msgs):
    text, spans = "", []
    for m in msgs:
        if m["role"] == "user":
            text += f"User: {m['content']}\nAssistant: "
        elif m["role"] == "assistant":
            s = len(text)
            text += m["content"] + "\n"
            spans.append((s, len(text)))
    return text, spans


def encode(tok, msgs, seq):
    text, spans = fmt(msgs)
    enc = tok(text, return_offsets_mapping=True)
    ids, offs = enc["input_ids"][:seq], enc["offset_mapping"][:seq]
    mask = [any(a <= o[0] < b for a, b in spans) for o in offs]
    return ids, mask


def logits_of(m, x):
    out = m(x)
    return (out.logits if hasattr(out, "logits") else out[0]).float()


@torch.no_grad()
def evaluate(m, data):
    m.eval()
    acc = {1: [0.0, 0, 0], 2: [0.0, 0, 0]}
    for ids, mask in data:
        x = torch.tensor([ids]).cuda()
        lg = logits_of(m, x)[0]
        mk = torch.tensor(mask).cuda()
        for s in acc:
            T = len(ids) - s
            tgt, mm = x[0, s:], mk[s:]
            if mm.sum() == 0:
                continue
            acc[s][0] += float(F.cross_entropy(lg[:T][mm], tgt[mm], reduction="sum"))
            acc[s][1] += int((lg[:T][mm].argmax(-1) == tgt[mm]).sum())
            acc[s][2] += int(mm.sum())
    m.train()
    return {f"+{s}": {"CE": v[0] / max(v[2], 1), "top1": v[1] / max(v[2], 1), "tokens": v[2]}
            for s, v in acc.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=float, default=50e6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bsz", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--seed", type=int, default=64)
    ap.add_argument("--eval-rows", type=int, default=200)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True,
                                             torch_dtype=torch.float32).cuda()
    test_rows = random.sample(pq.read_table(a.test).to_pylist(), a.eval_rows)
    test = [e for e in (encode(tok, r["messages"], a.seq) for r in test_rows) if len(e[0]) >= 16]
    before = evaluate(m, test)
    print("before", json.dumps(before), flush=True)

    train_rows = pq.read_table(a.train).to_pylist()
    random.shuffle(train_rows)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    tokens_per_step_est = a.bsz * a.seq * 0.6
    total_steps = max(10, int(a.tokens / tokens_per_step_est))
    warm = max(1, total_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    m.train()
    seen, step, ri, t0 = 0, 0, 0, time.time()
    while step < total_steps and ri < len(train_rows):
        batch = []
        while len(batch) < a.bsz and ri < len(train_rows):
            ids, mask = encode(tok, train_rows[ri]["messages"], a.seq)
            ri += 1
            if len(ids) >= 16 and any(mask):
                batch.append((ids, mask))
        L = max(len(i) for i, _ in batch)
        x = torch.zeros(len(batch), L, dtype=torch.long)
        y = torch.full((len(batch), L), -100, dtype=torch.long)
        for b, (ids, mask) in enumerate(batch):
            x[b, :len(ids)] = torch.tensor(ids)
            lab = torch.tensor([t if mk else -100 for t, mk in zip(ids, mask)])
            y[b, :len(ids)] = lab
        x, y = x.cuda(), y.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = logits_of(m, x)
        # correct next-token objective: logits at i predict token i+1 (ONE shift, here only)
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), y[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        seen += int((y[:, 1:] != -100).sum())
        step += 1
        if step % 50 == 0 or step == 1:
            print(f"step {step}/{total_steps} loss {loss.item():.3f} assistant_tokens {seen:,} "
                  f"{seen / (time.time() - t0):,.0f} tok/s", flush=True)
    after = evaluate(m, test)
    print("after", json.dumps(after), flush=True)
    # Same layout as the published checkpoint: 68 tensors, lm_head tied to wte and not stored.
    import os, shutil
    from safetensors.torch import save_file
    os.makedirs(a.out, exist_ok=True)
    sd = {k: v.detach().float().contiguous().cpu() for k, v in m.state_dict().items() if k != "lm_head.weight"}
    save_file(sd, f"{a.out}/model.safetensors", metadata={"format": "pt"})
    for f in ("config.json", "configuration_pebble.py", "modeling_pebble.py", "tokenizer.json",
              "tokenizer_config.json", "special_tokens_map.json"):
        if os.path.exists(f"{a.model}/{f}"):
            shutil.copy(f"{a.model}/{f}", f"{a.out}/{f}")
    json.dump({"before": before, "after": after, "steps": step, "assistant_tokens": seen,
               "args": vars(a)}, open(f"{a.out}/repair_result.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
