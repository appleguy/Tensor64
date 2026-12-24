"""Benchmark the trainer's eager attention at training shape: SDPA backends vs FlexAttention.

    python attn_bench.py --l1 TRAINER_L1_DIR --out RESULT.json [--rows 32 --context 512 --doclen 200 --iters 20]

Imports the given trainer's model.py (T64_QK_NORM=1, T64_FUSED_ATTN=0, as in the long run) and times one
Attention forward + backward under bf16 autocast for: SDPA default choice, SDPA forced to math / efficient /
cuDNN, FlexAttention with the document-causal block mask (T64_FLEX_ATTN), and the whole call as one torch.compile
region (T64_COMPILE_ATTN), when model.py has them.
Reports ms per call, peak memory, the CUDA kernels the default choice launches, and each mode's error against
an fp32 math reference (output and every gradient), so a numerics change can be judged against bf16 noise.
Author: tensor64-trainspeed (Claude Opus 5.5), session 4e74c277-7124-4b6e-b5cd-f45ae4217188.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def segments(rows, context, doclen, pad, gen, torch):
    """Packed rows: documents of geometric length (mean doclen), positions restart per document, optional -1 tail."""
    seg = torch.empty(rows, context, dtype=torch.long)
    pos = torch.empty(rows, context, dtype=torch.long)
    for r in range(rows):
        t, d = 0, 0
        end = context - int(pad)
        while t < end:
            n = int(torch.distributions.Geometric(probs=torch.tensor(1.0 / doclen)).sample().item()) + 1
            n = min(n, end - t)
            seg[r, t:t + n] = d
            pos[r, t:t + n] = torch.arange(n)
            t += n
            d += 1
        seg[r, end:] = -1
        pos[r, end:] = 0
    return seg, pos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--l1", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--rows", type=int, default=32)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--doclen", type=float, default=200.0)
    p.add_argument("--pad", type=int, default=0, help="padding tokens (segment -1) at the end of each row")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-gqa", dest="gqa", action="store_false",
                   help="repeat K/V to 8 heads (R1 gqa=False); default is the enable_gqa path, as training.fit builds R1(gqa=True)")
    a = p.parse_args()
    os.environ.update(T64_QK_NORM="1", T64_FUSED_ATTN="0", T64_CONTEXT=str(a.context))
    sys.path.insert(0, str(a.l1.resolve().parent))
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    M = __import__(f"{a.l1.name}.model", fromlist=["model"])
    has_flex = hasattr(M, "flex_histories")
    has_region = hasattr(M, "COMPILE_ATTN")
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    seg, pos = (t.to(dev) for t in segments(a.rows, a.context, a.doclen, a.pad, gen, torch))
    attn = M.Attention().to(dev)
    with torch.no_grad():  # trained-looking QK gains, not all ones
        attn.q_norm.uniform_(0.5, 2.0)
        attn.k_norm.uniform_(0.5, 2.0)
    z0 = torch.randn(a.rows, a.context, M.WIDTH, device=dev)
    gout = torch.randn(a.rows, a.context, M.WIDTH, device=dev)
    params = [attn.q.weight, attn.k.weight, attn.v.weight, attn.o.weight, attn.q_norm, attn.k_norm]

    def run(geometry, ctx=None, autocast=True, flex=False, region=False):
        M.FLEX_ATTN = flex
        if has_region:
            M.COMPILE_ATTN = region
        z = z0.clone().requires_grad_(True)
        for q in params:
            q.grad = None
        import contextlib
        with (ctx() if ctx else contextlib.nullcontext()), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            out, _ = attn(z, geometry, gqa=a.gqa)
        out.backward(gout)
        return out.detach().float(), [z.grad.float()] + [q.grad.float().clone() for q in params]

    dense = M.histories(seg, pos)
    modes = {
        "sdpa-default": (dense, None, False, False),
        "sdpa-math": (dense, lambda: sdpa_kernel([SDPBackend.MATH]), False, False),
        "sdpa-efficient": (dense, lambda: sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]), False, False),
        "sdpa-cudnn": (dense, lambda: sdpa_kernel([SDPBackend.CUDNN_ATTENTION]), False, False),
    }
    if has_region:  # T64_COMPILE_ATTN: the whole attention call as one torch.compile region
        modes["region-sdpa"] = (dense, None, False, True)
    result = dict(gqa=a.gqa, rows=a.rows, context=a.context, doclen=a.doclen, pad=a.pad, iters=a.iters, torch=torch.__version__,
                  device=torch.cuda.get_device_name(), cudnn=torch.backends.cudnn.version(), modes={})
    if has_flex:
        flex_geo = M.flex_histories(seg, pos)
        modes["flex"] = (flex_geo, None, True, False)
        if has_region:
            modes["region-flex"] = (flex_geo, None, True, True)
        bm = flex_geo[0]
        result["flex_block_density"] = float((bm.kv_num_blocks.sum() + (bm.full_kv_num_blocks.sum() if bm.full_kv_num_blocks is not None else 0))
                                             / (a.rows * (a.context // bm.BLOCK_SIZE[0]) * (a.context // bm.BLOCK_SIZE[1])))
    first = [n for n in ("sdpa-default", "flex", "region-flex", "region-sdpa") if n in modes]
    modes = {n: modes[n] for n in first + [n for n in modes if n not in first]}
    # fp32 reference: math kernel, no autocast
    ref_out, ref_grads = run(dense, lambda: sdpa_kernel([SDPBackend.MATH]), autocast=False)
    names = ["out", "z", "q", "k", "v", "o", "q_norm", "k_norm"]
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    def save():  # after every mode, so a timeout keeps what finished
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1) + "\n")
    # which kernels the default choice launches
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run(dense, None)
        torch.cuda.synchronize()
    timed = [(e.key[:120], round(e.self_device_time_total, 1)) for e in prof.key_averages() if e.self_device_time_total > 0]
    result["default_kernels_us"] = dict(sorted(timed, key=lambda kv: -kv[1])[:14])
    if has_flex:  # block-mask build cost: once per micro pass in the trainer
        M.flex_histories(seg, pos)
        torch.cuda.synchronize()
        start.record()
        for _ in range(a.iters):
            M.flex_histories(seg, pos)
        stop.record()
        torch.cuda.synchronize()
        result["flex_mask_build_ms"] = start.elapsed_time(stop) / a.iters
        start.record()
        for _ in range(a.iters):
            M.histories(seg, pos)
        stop.record()
        torch.cuda.synchronize()
        result["dense_mask_build_ms"] = start.elapsed_time(stop) / a.iters
    save()
    for name, (geo, ctx, flex, region) in modes.items():
        rec = {}
        try:
            out, grads = run(geo, ctx, flex=flex, region=region)
            for _ in range(3):
                run(geo, ctx, flex=flex, region=region)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start.record()
            for _ in range(a.iters):
                run(geo, ctx, flex=flex, region=region)
            stop.record()
            torch.cuda.synchronize()
            rec["ms_fwd_bwd"] = start.elapsed_time(stop) / a.iters
            rec["peak_extra_mb"] = (torch.cuda.max_memory_allocated() - base) / 2**20
            err = {}
            for n, x, r in zip(names, [out] + grads, [ref_out] + ref_grads):
                err[n] = float((x - r).norm() / r.norm().clamp_min(1e-30))
            rec["rel_err_vs_fp32"] = err
        except Exception as e:  # a backend that refuses these inputs
            rec["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
        result["modes"][name] = rec
        save()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
