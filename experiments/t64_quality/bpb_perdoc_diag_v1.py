#!/usr/bin/env python3
"""Per-document / per-position / per-token diagnostic of the G1 bits-per-byte view.

Diagnostic only (not a pre-registered score): it repeats bpb_rescore_v1._score_g1_documents
with the same segmentation and context, but keeps the per-token NLL so a G1 gap between two
tokenizer arms can be split by document, by byte position inside the document and by target token id.
The totals must reproduce the arm's bpb_rescore_v1.json g1_val block (checked with --reference).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from experiments.t64_quality.bpb_rescore_v1 import (
    LN2, _load_checkpoint, _piece_bytes, _read_jsonl, bf16_autocast, encode_pieces, sha256_file)

POSITION_EDGES = (0, 256, 512, 1024, 2048, 4096, 8192, 16384, 1 << 30)  # byte offsets of the target token start
TOKEN_EDGES = (0, 64, 128, 192, 256, 320, 384, 512, 1024, 2048, 4096, 1 << 30)  # target token index inside the document


@torch.inference_mode()
def score_documents(model, rows, tokenizer, device, max_len_override=0):
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    eos = tokenizer.token_to_id("<|endoftext|>")
    max_len = int(max_len_override or (model.cfg.max_seq_len if hasattr(model, "cfg") else 512))
    left_width = 2
    special = set(tokenizer.get_added_tokens_decoder())
    token_bytes = [0 if tid in special else len(_piece_bytes([tokenizer.id_to_token(tid)]))  # specials carry no document bytes
                   for tid in range(vocab)]
    tok_n = [0] * vocab
    tok_nll = [0.0] * vocab
    bins = [{"edge": POSITION_EDGES[i], "tokens": 0, "bytes": 0, "nll": 0.0} for i in range(len(POSITION_EDGES) - 1)]
    tbins = [{"edge": TOKEN_EDGES[i], "tokens": 0, "bytes": 0, "nll": 0.0} for i in range(len(TOKEN_EDGES) - 1)]
    docs = []
    for row in rows:
        target = encode_pieces(tokenizer, row["content_pieces"], ["<|endoftext|>"])
        if not target:
            continue
        initial_context = [eos]
        segment_width = min(max(1, max_len // 2), 256)
        nll_tokens = []
        for start in range(0, len(target), segment_width):
            seg = target[start:start + segment_width]
            history = initial_context + target[:start]
            context_count = min(len(history), max_len - len(seg) + 1)
            context = history[-context_count:]
            prior_stop = len(history) - context_count
            prior = history[max(0, prior_stop - left_width):prior_stop]
            left = [vocab] * left_width
            if prior:
                left[-len(prior):] = prior
            sequence = context + seg
            x = torch.as_tensor([sequence[:-1]], dtype=torch.long, device=device)
            y = torch.as_tensor([[-100] * (len(context) - 1) + seg], dtype=torch.long, device=device)
            left_t = torch.as_tensor([left], dtype=torch.long, device=device)
            with bf16_autocast(device):
                result = model(x, left_ctx=left_t)
            logits = result[0] if isinstance(result, tuple) else result
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1),
                                   ignore_index=-100, reduction="none").reshape(y.shape)
            nll_tokens.extend(loss[0, len(context) - 1:].tolist())
        if len(nll_tokens) != len(target):
            raise ValueError("per-token NLL count differs from target length")
        offset = 0
        for index, (tid, nll) in enumerate(zip(target, nll_tokens)):
            tok_n[tid] += 1
            tok_nll[tid] += nll
            for b in tbins:
                if index < TOKEN_EDGES[TOKEN_EDGES.index(b["edge"]) + 1]:
                    b["tokens"] += 1; b["bytes"] += token_bytes[tid]; b["nll"] += nll
                    break
            for b in bins:
                if offset < POSITION_EDGES[POSITION_EDGES.index(b["edge"]) + 1]:
                    b["tokens"] += 1; b["bytes"] += token_bytes[tid]; b["nll"] += nll
                    break
            offset += token_bytes[tid]
        if offset != int(row["utf8_bytes"]):
            raise ValueError("document token bytes differ from utf8_bytes")
        docs.append({"sample_index": row["sample_index"], "bytes": int(row["utf8_bytes"]),
                     "tokens": len(target), "nll": sum(nll_tokens)})
    return docs, bins, tbins, tok_n, tok_nll


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--g1-windows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", type=Path, help="bpb_rescore_v1.json of the same arm; totals must match")
    ap.add_argument("--max-len", type=int, default=0,
                    help="POST-HOC view: cap context+segment tokens (e.g. 256 = the training sequence length); 0 = the pre-registered model max_seq_len")
    ap.add_argument("--max-docs", type=int, default=0, help="debug: score only the first N documents")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.threads < 1 or args.threads > 8:
        raise SystemExit("threads must be 1..8")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model, meta = _load_checkpoint(args.checkpoint, tokenizer, device)
    rows = _read_jsonl(args.g1_windows)
    if args.max_docs:
        rows = rows[:args.max_docs]
    started = time.time()
    docs, bins, tbins, tok_n, tok_nll = score_documents(model, rows, tokenizer, device, args.max_len)
    total_nll = sum(d["nll"] for d in docs); total_tokens = sum(d["tokens"] for d in docs)
    total_bytes = sum(d["bytes"] for d in docs)
    out = {"schema": "t64-g1-perdoc-diag-v1", "checkpoint": str(args.checkpoint),
           "checkpoint_sha256": sha256_file(args.checkpoint), "tokenizer_sha256": sha256_file(args.tokenizer),
           "g1_windows_sha256": sha256_file(args.g1_windows), "max_seq_len": int(model.cfg.max_seq_len), "scoring_max_len": args.max_len or int(model.cfg.max_seq_len),
           "documents": len(docs), "target_utf8_bytes": total_bytes, "target_tokens": total_tokens,
           "nll_nats": total_nll, "nll_nats_per_token": total_nll / total_tokens,
           "bits_per_byte": total_nll / total_bytes / LN2, "position_bins": bins, "token_index_bins": tbins,
           "per_doc": docs, "token_n": tok_n, "token_nll": tok_nll, "seconds": round(time.time() - started, 2)}
    if args.reference and not args.max_docs and not args.max_len:
        ref = json.loads(args.reference.read_text(encoding="utf-8"))["results"]["g1_val"]
        out["reference_nll_nats_per_token"] = ref["nll_nats_per_token"]
        out["reference_abs_diff"] = abs(ref["nll_nats_per_token"] - out["nll_nats_per_token"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    if args.out.exists() or tmp.exists():
        raise FileExistsError(args.out)
    tmp.write_text(json.dumps(out) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_doc", "token_n", "token_nll")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
