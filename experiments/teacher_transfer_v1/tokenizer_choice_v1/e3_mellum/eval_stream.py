"""Score shared held-out UTF-8 documents in nats per byte, excluding controls."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

FAMILIES = ("fineweb", "tinystories", "instruct")
FAMILY_WEIGHTS = {"fineweb": .45 / .98, "tinystories": .20 / .98,
                  "instruct": .33 / .98}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def plan_document(tokenizer, text, context=256, stride=None):
    """Score every content target once in bounded, causal token windows.

    Default stride=context matches the trainer's non-overlapping windows and
    avoids one 256-token forward per target on long documents. A smaller stride
    provides a more expensive overlapping-context sensitivity analysis; stride=1
    recovers exact sliding context. EOS and padding do not count toward NLL.
    """
    if not isinstance(text, str) or not text or context < 1:
        raise ValueError("nonempty text and positive context required")
    stride = context if stride is None else stride
    if not 1 <= stride <= context:
        raise ValueError("stride must be between 1 and context")
    tokenizer.encode_special_tokens = True
    content = tokenizer.encode(text, add_special_tokens=False).ids
    if not content or any(token < 9 for token in content):
        raise ValueError("empty or control-bearing text encoding")
    if tokenizer.decode(content, skip_special_tokens=False) != text:
        raise ValueError("tokenizer cannot reconstruct input text")
    ids = [0, *content]
    windows = []
    t = 1
    while t < len(ids):
        # Retain at most context-stride preceding targets and score up to stride
        # new targets. With stride=context this is identical to trainer windows.
        start = max(0, t - 1 - (context - stride))
        stop = min(len(ids), t + stride)
        left = ([3] * max(0, 2 - start) + ids[max(0, start - 2):start])[-2:]
        windows.append((ids[start:stop - 1], left, ids[t:stop], t - 1 - start))
        t = stop
    return {"bytes": len(text.encode("utf-8")), "tokens": len(content), "windows": windows}


def run_windows(model, plans, device, batch):
    """NLL per plan; windows of equal input length are batched (no padding, so numerics match batch 1)."""
    nll = [0.0] * len(plans)
    buckets = {}
    for i, plan in enumerate(plans):
        for w in plan["windows"]:
            buckets.setdefault(len(w[0]), []).append((i, w))
    for items in buckets.values():
        for b in range(0, len(items), batch):
            chunk = items[b:b + batch]
            x = torch.tensor([w[0] for _, w in chunk], dtype=torch.long, device=device)
            left = torch.tensor([w[1] for _, w in chunk], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, _ = model(x, left_ctx=left)
                for k, (i, w) in enumerate(chunk):
                    scores = logits[k, w[3]:w[3] + len(w[2]), :].float()
                    targets = torch.tensor(w[2], dtype=torch.long, device=device)
                    nll[i] += F.cross_entropy(scores, targets, reduction="sum").item()
    for v in nll:
        if not math.isfinite(v):
            raise ValueError("nonfinite NLL")
    return nll


def summarize(rows):
    result = {}
    for family in FAMILIES:
        selected = [r for r in rows if r["family"] == family]
        if not selected:
            raise ValueError(f"missing evaluation family: {family}")
        nbytes = sum(r["bytes"] for r in selected)
        tokens = sum(r["tokens"] for r in selected)
        nll = sum(r["nll_nats"] for r in selected)
        result[family] = {"documents": len(selected), "bytes": nbytes,
                          "tokens": tokens, "nll_nats": nll,
                          "val_nll_per_token": nll / tokens,
                          "tokens_per_byte": tokens / nbytes,
                          "val_nll_per_byte": nll / nbytes,
                          "val_bpb": nll / nbytes / math.log(2)}
    # Standardize the family mix independent of document length and panel quotas.
    mixed = sum(FAMILY_WEIGHTS[f] * result[f]["val_nll_per_byte"] for f in FAMILIES)
    result["mixture"] = {"family_weights": FAMILY_WEIGHTS,
                         "val_nll_per_byte": mixed, "val_bpb": mixed / math.log(2)}
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("panel", "checkpoint", "tokenizer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--stride", type=int, default=None,
                        help="targets scored per forward; default=context matches training windows")
    parser.add_argument("--batch", type=int, default=16, help="equal-length windows per forward")
    args = parser.parse_args()
    if sha(args.panel) != args.panel_sha256:
        raise ValueError("held-out panel hash mismatch")
    from experiments.g2b_sft_design.templates import load_tokenizer
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
    tok = load_tokenizer(args.tokenizer)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tokenizer_sha = sha(args.tokenizer)
    if ck.get("g2b_replay_tokenizer_sha256") != tokenizer_sha:
        raise ValueError("checkpoint/tokenizer binding mismatch")
    model = T64CSHybrid(T64CSConfig(**ck["arch_config"]))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.enable_qat(bool(ck.get("qat_enabled")))
    model.to(args.device).eval()
    del ck
    rows, plans, metas = [], [], []
    seen_hashes = set()
    with args.panel.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("family") not in FAMILIES:
                raise ValueError("unknown held-out family")
            doc_sha = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            if row.get("sha256") != doc_sha or doc_sha in seen_hashes:
                raise ValueError("held-out document hash mismatch or duplicate")
            seen_hashes.add(doc_sha)
            plans.append(plan_document(tok, row["text"], args.context, args.stride))
            metas.append({"family": row["family"], "sha256": doc_sha})
    nlls = run_windows(model, plans, args.device, args.batch)
    for p, n, meta in zip(plans, nlls, metas):
        rows.append({"bytes": p["bytes"], "tokens": p["tokens"], "nll_nats": n, **meta})
    result = {"panel_sha256": args.panel_sha256, "tokenizer_sha256": tokenizer_sha,
              "checkpoint_sha256": sha(args.checkpoint), "context": args.context,
              "stride": args.context if args.stride is None else args.stride,
              "scoring_protocol": "trainer_nonoverlap" if args.stride in (None, args.context) else "overlap",
              "families": summarize(rows), "per_document": rows}
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    # Keep per-document evidence in the JSON artifact, not in the queue log.
    print(json.dumps({key: value for key, value in result.items() if key != "per_document"}))


if __name__ == "__main__":
    main()
