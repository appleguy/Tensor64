#!/usr/bin/env python3
"""Batched HF transformers prefill scorer writing top-k logprobs per token.

Sorts documents by length and packs batches up to a token budget (`--batch-tokens`),
computing `logsumexp` + `topk` on logits without materializing a second [B, L, V] tensor.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def peak_mem_mb(dev: str) -> float:
    if dev == "cuda":
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    if dev == "mps":
        return torch.mps.driver_allocated_memory() / (1024 * 1024)
    return 0.0


def sync(dev: str):
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--docs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    a = ap.parse_args()

    dev = pick_device()
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float16
    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    bos_id = tok.bos_token_id

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt, trust_remote_code=True).to(dev).eval()

    raw_docs = []
    with a.docs.open(encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if a.limit and i >= a.limit:
                break
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            raw_docs.append((r.get("id", str(i)), r["text"]))

    encoded = []
    for doc_id, text in raw_docs:
        ids = tok(text, add_special_tokens=False, truncation=True, max_length=a.max_len - (1 if bos_id is not None else 0))["input_ids"]
        if bos_id is not None:
            ids = [bos_id] + ids
        if len(ids) >= 2:
            encoded.append((doc_id, ids))

    # Length-sort to minimize padding waste in dynamic token-budget batches.
    encoded.sort(key=lambda x: len(x[1]))

    batches = []
    cur, cur_max = [], 0
    for item in encoded:
        n = len(item[1])
        nxt_max = max(cur_max, n)
        if cur and (len(cur) + 1) * nxt_max > a.batch_tokens:
            batches.append(cur)
            cur, cur_max = [item], n
        else:
            cur.append(item)
            cur_max = nxt_max
    if cur:
        batches.append(cur)

    # Warmup on one small batch
    with torch.inference_mode():
        w_ids = torch.tensor([encoded[0][1][:64]], device=dev)
        _ = model(w_ids, use_cache=False).logits
    sync(dev)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    t0 = time.monotonic()

    with a.out.open("w", encoding="utf-8") as fout, torch.inference_mode():
        for batch in batches:
            bs = len(batch)
            max_l = max(len(x[1]) for x in batch)
            inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=dev)
            mask = torch.zeros((bs, max_l), dtype=torch.long, device=dev)
            for i, (_, ids) in enumerate(batch):
                l = len(ids)
                inp[i, :l] = torch.tensor(ids, dtype=torch.long, device=dev)
                mask[i, :l] = 1

            logits = model(inp, attention_mask=mask, use_cache=False).logits
            # Position j predicts token j+1; compute logsumexp + topk without duplicating full [B, L, V] tensor.
            pred_logits = logits[:, :-1, :]
            lse = torch.logsumexp(pred_logits.float(), dim=-1, keepdim=True)
            top_v, top_i = torch.topk(pred_logits, a.topk, dim=-1)
            top_lp = (top_v.float() - lse).cpu().tolist()
            top_id = top_i.cpu().tolist()

            for i, (doc_id, ids) in enumerate(batch):
                n_pred = len(ids) - 1
                total_tokens += n_pred
                fout.write(json.dumps({
                    "id": doc_id,
                    "n": n_pred,
                    "ids": ids[1:],
                    "top_ids": top_id[i][:n_pred],
                    "top_lp": [[round(v, 4) for v in row] for row in top_lp[i][:n_pred]],
                }) + "\n")

    sync(dev)
    dt_s = time.monotonic() - t0
    tok_s = total_tokens / dt_s if dt_s > 0 else 0.0
    mem_mb = peak_mem_mb(dev)
    hrs_1b = (1e9 / tok_s / 3600.0) if tok_s > 0 else float("inf")
    summary = {
        "model": a.model,
        "device": dev,
        "dtype": a.dtype,
        "docs": len(encoded),
        "tokens": total_tokens,
        "sec": round(dt_s, 2),
        "tok_per_s": round(tok_s, 1),
        "gpu_mem_mb": round(mem_mb, 1),
        "hours_per_1b_tokens": round(hrs_1b, 2),
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
