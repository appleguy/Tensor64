"""Replay one exact D640 update on CPU, grouping differently at identical capacity."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from experiments.g2b_sft_design import sft_open
from experiments.g2b_sft_design.posttrain.audit_d640_bucket_overflow import load_model
from experiments.g2b_sft_design.posttrain.audit_d640_bucket_schedule import BATCH, HISTORY, SEED
from experiments.g2b_sft_design.posttrain.audit_d640_packed_prompt_context import digest
from experiments.g2b_sft_design.posttrain.fit_d640_prompt_replay import BUCKETS, HOLDOUT, SEQ
from experiments.g2b_sft_design.posttrain.plan_d640_prompt_replay import frames
from experiments.g2b_sft_design.templates import ASSISTANT, EOS, IGNORE, PAD, load_tokenizer

MICRO = 2


def trace_routes(idx, valid, capacity, experts):
    if (idx.shape != (valid.numel(), 1) or valid.ndim != 1 or valid.dtype != torch.bool
            or capacity < 1 or bool(((idx < 0) | (idx >= experts)).any())):
        raise ValueError("invalid masked top-1 dispatch")
    routes = idx[:, 0][valid]
    counts = F.one_hot(routes, experts)
    rank = (counts.cumsum(0) - 1).gather(1, routes[:, None]).flatten()
    return routes, rank >= capacity


def schedule(train):
    rows = []
    for doc in train:
        for frame in frames(len(doc["x"]), doc["x"].index(ASSISTANT) + 1, SEQ, HISTORY):
            rows.append((doc["id"], doc, frame))
    update = next(sft_open.batches(rows, BATCH, random.Random(SEED)))
    pinned = []
    for ident, doc, frame in update:
        x, y = frame.materialize(doc)
        if PAD in x or not 0 < len(x) <= SEQ:
            raise ValueError("invalid real row")
        key = hashlib.sha256(f"{ident}|{frame.first_new}".encode()).hexdigest()
        bucket = next(b for b in BUCKETS if b >= len(x))
        pinned.append((key, bucket, x, y))
    if len({r[0] for r in pinned}) != BATCH:
        raise ValueError("duplicate replay row identity")
    return pinned


@torch.no_grad()
def arm(model, rows):
    out, auxiliaries, capacities = {}, [], set()
    ll = max(2, max(model.cfg.engram_v2["orders"]) - 1)
    for start in range(0, len(rows), MICRO):
        batch = rows[start:start+MICRO]
        x, y, left = sft_open.tensors(
            [dict(x=x + [PAD]*(SEQ-len(x)), y=y + [IGNORE]*(SEQ-len(y)))
             for _, _, x, y in batch], ll, torch.device("cpu"))
        valid = x.flatten() != PAD
        trace = []
        def inspect(_module, args, kwargs):
            if not torch.equal(valid, kwargs["valid"]):
                raise ValueError("model dispatch does not use expected PAD mask")
            capacities.add(args[3])
            trace.append(trace_routes(args[1], valid, args[3], model.cfg.num_experts))
        hooks = [blk.experts.register_forward_pre_hook(inspect, with_kwargs=True) for blk in model.blocks]
        try:
            lg, aux = model(x, left_ctx=left)
        finally:
            for h in hooks:
                h.remove()
        routes, drops = (torch.stack(t) for t in zip(*trace, strict=True))
        if abs(float(drops.float().mean()) - float(model.last_stats["expert_drop_frac"])) > 1e-7:
            raise ValueError("observed drops disagree with model statistics")
        auxiliaries.append(float(aux))
        offset = 0
        for i, (key, _, xx, yy) in enumerate(batch):
            n = len(xx)
            label = y[i, :n] != IGNORE
            logits = lg[i, :n][label].float()
            target = y[i, :n][label]
            nll = F.cross_entropy(logits, target, reduction="sum")
            out[key] = dict(routes=routes[:, offset:offset+n], drops=drops[:, offset:offset+n],
                            targets=torch.tensor(yy), top1=logits.argmax(-1), nll=float(nll))
            offset += n
    if len(capacities) != 1:
        raise ValueError("did not maintain one common expert capacity")
    return out, sum(auxiliaries)/len(auxiliaries), capacities.pop()


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("update memberships differ")
    counts = {scope: Counter(positions=0, routes_changed=0, accepted_to_dropped=0, dropped_to_accepted=0)
              for scope in ("all_inputs", "ce_labels", "eos_labels")}
    top1_changed = 0
    for k in a:
        old, new = a[k], b[k]
        targets = old["targets"]
        if not torch.equal(targets, new["targets"]):
            raise ValueError("row labels changed")
        top1_changed += int((old["top1"] != new["top1"]).sum())
        for scope, keep in zip(counts, (torch.ones_like(targets, dtype=torch.bool),
                                        targets != IGNORE, targets == EOS), strict=True):
            d0, d1 = old["drops"][:, keep], new["drops"][:, keep]
            counts[scope].update(positions=int(keep.sum()),
                                 routes_changed=int((old["routes"][:, keep] != new["routes"][:, keep]).sum()),
                                 accepted_to_dropped=int((~d0 & d1).sum()),
                                 dropped_to_accepted=int((d0 & ~d1).sum()))
    n = counts["ce_labels"]["positions"]
    return dict(scopes={k: dict(v) for k, v in counts.items()}, labeled_top1_changed=top1_changed,
                ce_original=sum(v["nll"] for v in a.values())/n,
                ce_regrouped=sum(b[k]["nll"] for k in a)/n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "records", "tokenizer"):
        p.add_argument(name, type=Path)
        p.add_argument("--"+name+"-sha", required=True)
    args = p.parse_args()
    pins = {name: getattr(args, name+"_sha") for name in ("checkpoint", "records", "tokenizer")}
    for name, sha in pins.items():
        if digest(getattr(args, name)) != sha:
            p.exit(2, f"{name} SHA-256 mismatch\n")
    torch.set_num_threads(4)
    model, step = load_model(args.checkpoint)
    docs = sft_open.load_documents(args.records, load_tokenizer(args.tokenizer), objective="instruction")
    train, _ = sft_open.split(docs, HOLDOUT)
    rows = schedule(train)
    grouped = sorted(rows, key=lambda r: r[1])
    a, aux_a, cap_a = arm(model, rows)
    b, aux_b, cap_b = arm(model, grouped)
    if cap_a != cap_b or cap_a != 205:
        raise ValueError("common fixed-512 capacity does not match predeclared control")
    print(json.dumps(dict(
        scope="one predeclared optimizer update of eager CPU FP32/Q15; same width/capacity; no backward or weight update",
        sha256=pins, step=step, torch=torch.__version__, expert_capacity=cap_a, micro=MICRO, seq=SEQ,
        seed=SEED, history=HISTORY, holdout_frac=HOLDOUT,
        original_order=[r[0] for r in rows], regrouped_order=[r[0] for r in grouped],
        aux_original=aux_a, aux_regrouped=aux_b, **compare(a, b),
    ), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
