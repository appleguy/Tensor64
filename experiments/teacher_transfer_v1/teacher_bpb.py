#!/usr/bin/env python3
"""Teacher bits-per-byte on identical byte strings (plan A.4).

BPB = total NLL (bits) / total UTF-8 bytes of the *scored text*, never per-token NLL.
Two window modes, both cut at character boundaries so every model sees the same byte strings:
  bytes1024   windows of <=1024 UTF-8 bytes (full teacher use)
  stu128      windows of 128 *student* (our 8K tokenizer) tokens, boundaries taken from the student's
              token offsets (matches the student's context; ~498 B at 3.89 B/token)
Each window is scored independently: input = [bos] + teacher_ids(window); every window token is scored,
so every byte is scored once. Qwen's tokenizer NFC-normalises; the denominator stays the ORIGINAL bytes
(identical across models). The bias is only for non-NFC input (rare in these sets).

Paths: batch-1 (CPU, any device) and batched padded (CUDA). Both give the same numbers up to dtype noise.
Use the tokenizers library directly (tokenizer.json); no transformers needed for tokenization.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_common import load_tokenizer, read_jsonl_texts, sha256_file  # noqa: E402

LN2 = math.log(2.0)


def byte_windows(text: str, max_bytes: int = 1024) -> list[str]:
    out, cur, n = [], [], 0
    for ch in text:
        b = len(ch.encode("utf-8"))
        if n + b > max_bytes and cur:
            out.append("".join(cur))
            cur, n = [], 0
        cur.append(ch)
        n += b
    if cur:
        out.append("".join(cur))
    return out


def student_token_windows(text: str, student_tok, n_tokens: int = 128) -> list[str]:
    enc = student_tok.encode(text, add_special_tokens=False)
    offs = enc.offsets
    cuts = [0]
    for i in range(n_tokens, len(offs), n_tokens):
        c = offs[i][0]
        if c > cuts[-1]:
            cuts.append(c)
    cuts.append(len(text))
    return [text[a:b] for a, b in zip(cuts, cuts[1:]) if b > a]


def make_windows(text: str, mode: str, student_tok=None, window_bytes=1024, student_tokens=128) -> list[str]:
    if mode == "bytes1024":
        return byte_windows(text, window_bytes)
    if mode == "stu128":
        return student_token_windows(text, student_tok, student_tokens)
    raise ValueError(mode)


def _window_ids(tok, text: str, bos_id: int) -> list[int]:
    return [bos_id] + tok.encode(text, add_special_tokens=False).ids


def _seq_nll(logits: torch.Tensor, ids: torch.Tensor) -> float:
    """Sum NLL (nats) of ids[1:] given logits[:-1]; fp32 log-softmax."""
    return F.cross_entropy(logits[:-1].float(), ids[1:], reduction="sum").item()


@torch.no_grad()
def score_windows(model, tok, windows: list[str], bos_id: int, device="cpu", batch_size: int = 1) -> list[dict]:
    """Per-window {nll_nats, bytes, tokens}. batch_size==1 is the CPU path; >1 pads right (CUDA path)."""
    seqs = [_window_ids(tok, w, bos_id) for w in windows]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    res: list[dict | None] = [None] * len(seqs)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        L = max(len(seqs[i]) for i in idx)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        mask = torch.zeros(len(idx), L, dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
            mask[r, :len(seqs[i])] = 1
        ids, mask = ids.to(device), mask.to(device)
        logits = model(input_ids=ids, attention_mask=mask).logits
        for r, i in enumerate(idx):
            n = len(seqs[i])
            res[i] = {"nll_nats": _seq_nll(logits[r, :n], ids[r, :n]), "bytes": len(windows[i].encode("utf-8")),
                      "tokens": n - 1}
    return res  # type: ignore[return-value]


def bpb_for_docs(model, tok, docs: list[str], bos_id: int, mode: str, student_tok=None, device="cpu",
                 batch_size=1, window_bytes=1024, student_tokens=128) -> dict:
    per_doc = []
    for t in docs:
        ws = make_windows(t, mode, student_tok, window_bytes, student_tokens)
        r = score_windows(model, tok, ws, bos_id, device, batch_size)
        nll = sum(x["nll_nats"] for x in r)
        nb = sum(x["bytes"] for x in r)
        assert nb == len(t.encode("utf-8")), "windows must tile the document bytes exactly"
        per_doc.append({"bits": nll / LN2, "bytes": nb, "tokens": sum(x["tokens"] for x in r), "windows": len(r)})
    tb = sum(d["bits"] for d in per_doc)
    nb = sum(d["bytes"] for d in per_doc)
    return {"bpb": tb / nb, "total_bits": tb, "total_bytes": nb, "tokens": sum(d["tokens"] for d in per_doc),
            "windows": sum(d["windows"] for d in per_doc),
            "per_doc_bpb": [d["bits"] / d["bytes"] if d["bytes"] else float("nan") for d in per_doc]}


def load_hf_causal_lm(model_dir: str, dtype: str, device: str, quant: str = "none"):
    """Qwen3.5 needs a transformers release with qwen3_5 (+ flash-linear-attention for fast DeltaNet);
    UNVERIFIED on this Mac (transformers 4.50.3 predates it). Run-sheet step 0 checks it on the GPU host.
    quant 'nf4' / 'int8' = bitsandbytes weight quantization on one CUDA device (needs bitsandbytes; a declared confound against
    bf16). Fused-expert MoE weights may stay unquantized in some transformers releases: the caller records peak memory, which
    shows whether the 4-bit route really shrank the model."""
    from transformers import AutoModelForCausalLM
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    if quant == "none":
        m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dt)
        return m.to(device).eval()
    from transformers import BitsAndBytesConfig
    if quant == "nf4":
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dt)
    elif quant == "int8":
        q = BitsAndBytesConfig(load_in_8bit=True)
    else:
        raise ValueError(f"unknown quant {quant!r}")
    m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dt, quantization_config=q, device_map={"": device})
    return m.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", required=True, help="local HF snapshot dir (pinned revision)")
    ap.add_argument("--tokenizer", help="tokenizer.json (default: <model-dir>/tokenizer.json)")
    ap.add_argument("--student-tokenizer", default="experiments/t64_quality/tokenizer.json")
    ap.add_argument("--set", action="append", required=True, help="sets/*.jsonl (repeatable)")
    ap.add_argument("--mode", choices=["bytes1024", "stu128"], default="bytes1024")
    ap.add_argument("--bos-token", default="<|endoftext|>")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--batch-size", type=int, default=1, help="1 = CPU path; 8-32 on CUDA")
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = load_tokenizer(a.tokenizer or Path(a.model_dir) / "tokenizer.json")
    stu = load_tokenizer(a.student_tokenizer)
    bos = tok.token_to_id(a.bos_token)
    assert bos is not None, f"{a.bos_token} not in tokenizer"
    model = load_hf_causal_lm(a.model_dir, a.dtype, a.device)
    out = {"model_dir": a.model_dir, "mode": a.mode, "dtype": a.dtype, "device": a.device, "bos": a.bos_token,
           "tokenizer_sha256": sha256_file(a.tokenizer or Path(a.model_dir) / "tokenizer.json"), "sets": {}}
    for sp in a.set:
        docs = read_jsonl_texts(sp)
        if a.max_docs:
            docs = docs[:a.max_docs]
        t0 = time.time()
        r = bpb_for_docs(model, tok, docs, bos, a.mode, stu, a.device, a.batch_size)
        r.update(set_sha256=sha256_file(sp), docs=len(docs), seconds=round(time.time() - t0, 1))
        out["sets"][Path(sp).stem] = r
        print(Path(sp).stem, a.mode, "BPB", round(r["bpb"], 4), "docs", len(docs), "s", r["seconds"], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
