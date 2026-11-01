#!/usr/bin/env python3
"""CPU-only isolated microbenchmark: existing dense vs selected-only byte KD.

Not a production trainer benchmark. No CUDA, real teacher data or new model.
Measures forward+backward with identical fixed logits, first-byte event map,
eligible mask, and objective. Use --output for an aggregate-only JSON receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
import posttrained_byte_kd_torch_v1 as kd


def dense_reference(logits, q, eligible, mapping):
    """Original student softmax-before-mask objective."""
    all_p = kd.student_event_probs(logits, mapping).reshape(-1, kd.N_EVENTS)
    flat_q = q.reshape(-1, kd.N_EVENTS)
    eligible = eligible.reshape(-1)
    sp = all_p[eligible, :kd.BYTE_CLASSES]
    tq = flat_q[eligible, :kd.BYTE_CLASSES]
    sp = sp / sp.sum(-1, keepdim=True)
    tq = tq / tq.sum(-1, keepdim=True)
    return -(tq * sp.clamp_min(torch.finfo(torch.float32).tiny).log()).sum(-1).mean()


def run(positions: int, admitted: int, trials: int, *, seed=20261101):
    if admitted < 1 or admitted > positions or positions < 1 or trials < 3:
        raise ValueError("invalid benchmark position/dose/trials")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    x = torch.randn((positions, kd.VOCAB), dtype=torch.float32,
                    requires_grad=True)
    q = torch.zeros((positions, kd.N_EVENTS), dtype=torch.float32)
    q[:, 97], q[:, 98] = 0.55, 0.44
    q[:, kd.NATIVE_EOT], q[:, kd.UNMATCHED] = 0.005, 0.005
    allowed = torch.zeros(positions, dtype=torch.bool)
    allowed[torch.linspace(0, positions-1, admitted).long()] = True
    actual = int(allowed.sum())
    if actual != admitted:
        raise ValueError("duplicate eligible positions in benchmark setup")
    mapping = torch.arange(kd.VOCAB, dtype=torch.long) % kd.BYTE_CLASSES
    mapping[0], mapping[1] = kd.NATIVE_EOT, kd.UNMATCHED
    def measure(fn):
        x.grad = None
        start = time.perf_counter()
        out = fn()
        out.backward()
        return time.perf_counter()-start, out.detach().item(), x.grad.detach().clone()

    # Warm each path first to discount import and allocator start.
    measure(lambda: dense_reference(x, q, allowed, mapping))
    measure(lambda: kd.ordinary_byte_kd(x,q,allowed,mapping)[0])
    old, new = [], []
    old_v, new_v, old_grad, new_grad = None, None, None, None
    # Alternate order to avoid systematic warmed-cache advantage.
    for j in range(trials):
        if j % 2:
            t, new_v, new_grad = measure(
                lambda: kd.ordinary_byte_kd(x,q,allowed,mapping)[0])
            new.append(t)
            t, old_v, old_grad = measure(
                lambda: dense_reference(x,q,allowed,mapping))
            old.append(t)
        else:
            t, old_v, old_grad = measure(
                lambda: dense_reference(x,q,allowed,mapping))
            old.append(t)
            t, new_v, new_grad = measure(
                lambda: kd.ordinary_byte_kd(x,q,allowed,mapping)[0])
            new.append(t)
    err = (old_grad-new_grad).abs().max().item()
    if abs(old_v-new_v)>2e-6 or err>2e-6:
        raise AssertionError("original and sparse training loss/grad diverged")
    before=statistics.median(old); after=statistics.median(new)
    return {
        "schema": "t64-sparse-byte-KD-CPU-only-equivalence-benchmark-v1",
        "evidence": "SYNTHETIC_CPU_ONLY_NOT_REAL_TEACHER_OR_STUDENT",
        "random_seed":seed, "threads":2,
        "student_positions":positions,
        "qualified_kd_positions":admitted,
        "qualified_fraction":admitted/positions,
        "student_logits_width":kd.VOCAB,
        "trials_per_variant":trials,
        "median_dense_forward_backward_seconds":before,
        "median_sparse_forward_backward_seconds":after,
        "median_speedup_dense_over_sparse":before/after,
        "old_softmax_elements":positions*kd.VOCAB,
        "new_softmax_elements":admitted*kd.VOCAB,
        "softmax_elements_ratio":positions/admitted,
        "max_gradient_difference":err,
        "absolute_loss_difference":abs(old_v-new_v),
        "teacher_model_loaded":False, "used_GPU":False,
        "source_training_ready":False,
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--positions",type=int,default=256)
    p.add_argument("--eligible",type=int,default=8)
    p.add_argument("--trials",type=int,default=9)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    rec=run(args.positions,args.eligible,args.trials)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(rec,f,sort_keys=True,indent=2)
        f.write("\n")
    print(json.dumps({"output_sha256":hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      **rec},sort_keys=True))


if __name__=="__main__":
    main()
