"""One matched CPU Q15 backward pair; no optimizer, weight writes, or training run."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.g2b_sft_design import sft_open
from experiments.g2b_sft_design.posttrain.audit_d640_bucket_overflow import load_model, select
from experiments.g2b_sft_design.posttrain.audit_d640_packed_prompt_context import digest
from experiments.g2b_sft_design.posttrain.fit_d640_prompt_replay import HOLDOUT, SEQ
from experiments.g2b_sft_design.templates import IGNORE, PAD, load_tokenizer

BUCKET = 128


def backward(model, selected, extent, cap):
    batch = []
    for _, doc, f in selected:
        x, y = f.materialize(doc)
        n = extent - len(x)
        if n < 0 or PAD in x:
            raise ValueError("invalid frame or PAD in original")
        batch.append(dict(x=x + n*[PAD], y=y + n*[IGNORE]))
    left_len = max(2, max(model.cfg.engram_v2["orders"]) - 1)
    x, y, left = sft_open.tensors(batch, left_len, torch.device("cpu"))
    nlab = int((y != IGNORE).sum())
    caps = []
    def matched(_module, args, kwargs):
        if not torch.equal(kwargs["valid"], x.flatten() != PAD):
            raise ValueError("PAD mask mismatch")
        caps.append(cap if cap is not None else args[3])
        if cap is not None:
            return (*args[:3], cap, *args[4:]), kwargs

    handles = [blk.experts.register_forward_pre_hook(matched, with_kwargs=True) for blk in model.blocks]
    try:
        logits, aux = model(x, left_ctx=left)
        # sft_open's CE objective for exactly one microbatch and aux coefficient .01.
        ce = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(),
                             reduction="sum", ignore_index=IGNORE) / nlab
        loss = ce + .01 * aux
        loss.backward()
    finally:
        for h in handles:
            h.remove()
    if not caps or len(set(caps)) != 1 or nlab == 0:
        raise ValueError("invalid capacity or label count")
    return dict(extent=extent, capacity=caps[0], expert_calls=len(caps), labels=nlab,
                ce=float(ce.detach()), aux=float(aux.detach()), loss=float(loss.detach()))


def gradient_metrics(a, b, block=2**20):
    if a.shape != b.shape or a.dtype != b.dtype or a.layout != torch.strided or b.layout != torch.strided:
        raise ValueError("gradient geometry mismatch")
    aa, bb = a.reshape(-1), b.reshape(-1)
    max_delta, base_sq, delta_sq, different, changed_support = 0., 0., 0., 0, 0
    for x, y in zip(aa.split(block), bb.split(block), strict=True):
        xd, yd = x.double(), y.double()
        delta = xd - yd
        max_delta = max(max_delta, float(delta.abs().max()))
        base_sq += float(torch.dot(xd, xd))
        delta_sq += float(torch.dot(delta, delta))
        different += int(torch.count_nonzero(delta))
        changed_support += int(torch.count_nonzero((xd == 0) != (yd == 0)))
    if not all(map(math.isfinite, (max_delta, base_sq, delta_sq))):
        raise ValueError("non-finite gradient")
    return dict(elements=aa.numel(), different=different, changed_zero_support=changed_support,
                max_abs_delta=max_delta, reference_l2=math.sqrt(base_sq), delta_l2=math.sqrt(delta_sq))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "records", "tokenizer"):
        p.add_argument(name, type=Path)
        p.add_argument("--" + name + "-sha", required=True)
    a = p.parse_args()
    for name in ("checkpoint", "records", "tokenizer"):
        if digest(getattr(a, name)) != getattr(a, name + "_sha"):
            raise ValueError(f"{name} digest mismatched")
    torch.set_num_threads(4)
    model, step = load_model(a.checkpoint)
    docs = sft_open.load_documents(a.records, load_tokenizer(a.tokenizer), objective="instruction")
    train, _ = sft_open.split(docs, HOLDOUT)
    frames = select(train)[BUCKET]
    baseline = backward(model, frames, SEQ, None)
    gradients = {n: v.grad for n, v in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    trial = backward(model, frames, BUCKET, baseline["capacity"])
    stats, both_absent = {}, []
    for name, parameter in model.named_parameters():
        aa, bb = gradients.pop(name), parameter.grad
        if aa is None and bb is None:
            both_absent.append(name)
        elif aa is None or bb is None:
            raise ValueError(f"gradient presence differs: {name}")
        else:
            stats[name] = gradient_metrics(aa, bb)
        parameter.grad = None
    print(json.dumps(dict(
        scope="one eager CPU FP32/Q15 STE matched pair; no clipping, optimizer, compile, or GPU",
        checkpoint_sha256=a.checkpoint_sha, records_sha256=a.records_sha, tokenizer_sha256=a.tokenizer_sha,
        step=step, torch=torch.__version__, holdout_frac=HOLDOUT, history=32, aux_coef=.01,
        frame_sha256=[f[0] for f in frames], fixed=baseline, matched_bucket=trial,
        both_absent=both_absent, gradients=stats,
    ), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
