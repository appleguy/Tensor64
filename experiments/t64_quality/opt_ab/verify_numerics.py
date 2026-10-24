#!/usr/bin/env python3
"""Operator-run kernel checks; explicit device only, no automatic CUDA use."""
import argparse
import copy
import io
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
import torch.nn.functional as F
from experiments.t64_quality import kernel_optimizations as K, triton_kernels_v1 as T
from experiments.t64_quality.engram_v2 import engram_v2_indices
from experiments.t64_quality.model import fake_quantize_tile_int4
from experiments.t64_quality.t64cs_hybrid import _fq_stacked, StreamedExpertPool, bf16_autocast
from experiments.t64_quality.pinned_prefetch import prefetch_batches


def check(device):
    torch.manual_seed(1997)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    atol, rtol = (0.002, 0.02) if device.type == "cuda" else (1e-5, 1e-4)

    def close(a, b, exact=False):
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), "nonfinite tensor"
        torch.testing.assert_close(a, b, atol=0 if exact else atol, rtol=0 if exact else rtol)

    # Triton QAT must preserve quant bins AND STE; include tiny scales/zeros/ties.
    for shape in ((64, 128), (64, 70), (6, 64, 128)):
        for kind in ("random", "tiny", "ties", "zero"):
            w = torch.randn(shape, device=device)
            if kind == "tiny": w *= 1e-9
            if kind == "zero": w.zero_()
            if kind == "ties":
                w = ((torch.arange(w.numel(), device=device).reshape(shape) % 15).float() - 7) / 2
                w.reshape(-1)[::512] = 7
            a, b = w.requires_grad_(), w.detach().clone().requires_grad_(True)
            qa = fake_quantize_tile_int4(a) if len(shape) == 2 else _fq_stacked(a)
            qb = T.triton_fake_quant_tile_int4(b) if len(shape) == 2 else T.triton_fq_stacked_int4(b)
            close(qa, qb, exact=True)
            grad = torch.randn_like(qa)
            qa.backward(grad); qb.backward(grad)
            close(a.grad, b.grad, exact=True)
    print("PASS QAT random/zero/tiny/rounding ties + STE", flush=True)

    eng = SimpleNamespace(orders=(2, 3), heads=4, rows=(1179659, 1966087), sentinel=8192, seed=1997)
    ids = torch.randint(8192, (4, 128), device=device)
    for left in (None, ids[:, :1], ids[:, :2]):
        expected = engram_v2_indices(ids, eng.orders, eng.heads, eng.rows, eng.sentinel, left, eng.seed)
        close(torch.stack([ix for per in expected for ix in per]), T.vectorized_engram_v2_indices(eng, ids, left), exact=True)
    print("PASS full-modulus Engram hashes (no large tables allocated)", flush=True)

    for k, capacity in ((1, 1), (1, 64), (2, 1)):
        for method in (K.moe_forward_compact, K.moe_forward_grouped_mm, T.moe_forward_triton):
            ref = StreamedExpertPool(64, 128, 6).to(device)
            ref.w_gate_up.data.normal_(std=0.02); ref.w_down.data.normal_(std=0.02)
            ref.dispatch_mode = "static"
            opt = copy.deepcopy(ref)
            # Deliberately empty experts and overflowing first expert.
            idx = torch.zeros(32, k, device=device, dtype=torch.long)
            if k == 2: idx[:, 1] = 2
            x = torch.randn(32, 64, device=device, requires_grad=True)
            z = x.detach().clone().requires_grad_(True)
            p = torch.rand(32, k, device=device, requires_grad=True)
            q = p.detach().clone().requires_grad_(True)
            with bf16_autocast(device):
                a, da = ref(x, idx, p, capacity, qat=True)
                b, db = method(opt, z, idx, q, capacity, qat=True)
            close(a, b); close(da, db)
            a.float().square().mean().backward(); b.float().square().mean().backward()
            for ga, gb in ((x.grad, z.grad), (p.grad, q.grad), (ref.w_gate_up.grad, opt.w_gate_up.grad), (ref.w_down.grad, opt.w_down.grad)):
                close(ga, gb)
    print("PASS MoE outputs/input/router/both expert gradients, overflow/empty/top-k fallback", flush=True)

    if device.type == "cuda":
        backends = ["sdpa_math"]
        if torch.backends.cuda.is_flash_attention_available():
            backends.append("sdpa_flash")
        else:
            print("SKIP sdpa_flash (this torch build has no flash attention; flag stays out of the frozen set)", flush=True)
        for backend in backends:
            a = [torch.randn(2, h, 256, 64, dtype=torch.bfloat16, device=device, requires_grad=True) for h in (8, 2, 2)]
            b = [t.detach().clone().requires_grad_(True) for t in a]
            with K.make_sdpa_context_fn([backend], device)():
                y = F.scaled_dot_product_attention(a[0], a[1].repeat_interleave(4, 1), a[2].repeat_interleave(4, 1), is_causal=True)
                z = F.scaled_dot_product_attention(*b, is_causal=True, enable_gqa=True)
            close(y, z)
            y.float().square().mean().backward(); z.float().square().mean().backward()
            for x, t in zip(a, b): close(x.grad, t.grad)
        print("PASS CUDA bf16 native GQA math (+flash when available) forward/backward", flush=True)

    for ce in (K.chunked_fp32_cross_entropy, T.triton_cross_entropy):
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        a = torch.randn(2, 32, 256, device=device, dtype=dtype, requires_grad=True)
        b = a.detach().clone().requires_grad_(True)
        y = torch.randint(256, (2, 32), device=device); y[:, :3] = -100
        la, lb = F.cross_entropy(a.float().flatten(0, 1), y.flatten()), ce(b, y)
        close(la, lb); la.backward(); lb.backward(); close(a.grad, b.grad)
    print("PASS chunked/Triton CE ignore-index loss + gradients", flush=True)

    # Deferred gradient rows overlap across microbatches; flush before clipping.
    a = torch.randn(101, 16, device=device, requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    accumulator = K.DeferredEmbeddingGrads()
    for _ in range(4):
        ix = torch.randint(8, (2, 32), device=device)
        la = F.embedding(ix, a).square().mean() / 4
        lb = accumulator.embedding(ix, b).square().mean() / 4
        close(la, lb); la.backward(); lb.backward()
    accumulator.flush(); close(a.grad, b.grad)
    print("PASS deferred Engram multi-microbatch gradients", flush=True)

    # Verify pinned ordering and step-boundary drain across 1000 draws.
    generator = torch.Generator().manual_seed(2026)
    expected = [(torch.randint(8192, (2, 8), generator=generator),) for _ in range(1001)]
    draws = iter(expected)
    for i, batch in enumerate(prefetch_batches(lambda: next(draws), 1000, device)):
        close(expected[i][0], batch[0].cpu(), exact=True)
    assert next(draws) is expected[1000]
    print("PASS 1000 pinned-prefetch draws; no draw past boundary", flush=True)

    if device.type == "cuda":
        p = torch.randn(32, device=device, requires_grad=True)
        source = torch.optim.AdamW([p], lr=1e-3, fused=True, capturable=True)
        p.square().sum().backward(); source.step(); source.zero_grad(set_to_none=True)
        buffer = io.BytesIO(); torch.save(source.state_dict(), buffer); buffer.seek(0)
        saved = torch.load(buffer, map_location="cpu", weights_only=True)
        for target_device in (device, torch.device("cpu")):
            q = p.detach().to(target_device).clone().requires_grad_(True)
            target = torch.optim.AdamW([q], lr=1e-3, fused=target_device.type == "cuda", capturable=False)
            target.load_state_dict(copy.deepcopy(saved))
            for group in target.param_groups:
                group["capturable"] = False
                group["fused"] = target_device.type == "cuda"
            q.square().sum().backward(); target.step()
            baseline = p.detach().clone().requires_grad_(True)
            reference = torch.optim.AdamW([baseline], lr=1e-3, fused=True, capturable=True)
            reference.load_state_dict(copy.deepcopy(source.state_dict()))
            baseline.square().sum().backward(); reference.step()
            torch.testing.assert_close(baseline.detach().cpu(), q.detach().cpu(), atol=1e-6, rtol=1e-5)
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(reference.state[baseline][key].cpu(), target.state[q][key].cpu(), atol=1e-6, rtol=1e-5)
        print("PASS capturable checkpoint reload -> CUDA noncapturable / CPU", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda:0", "cuda:1"))
    args = parser.parse_args()
    check(torch.device(args.device))
