"""GPU0-queue forward/backward microbenchmark for one SwiGLU QAT layer.

Synthetic inputs; reports tokens/s for this single layer, NOT a model-level
training rate. This does not establish full decoder or ROM parity.
"""
import argparse
import json
import time
import torch
import torch.nn.functional as F
from codesign.numerics_v1 import cuda_qat


def ffn_forward(x, gate, up, down, linear):
    return linear(F.silu(linear(x, gate)) * linear(x, up), down)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=('linear_fp64_ste', 'linear_batched_fp64_ste', 'linear_int8_ste', 'linear_chunk_ste'), default='linear_batched_fp64_ste')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--width', type=int, default=512)
    p.add_argument('--hidden', type=int, default=704)
    p.add_argument('--steps', type=int, default=10)
    args = p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    if args.batch < 1 or args.steps < 1 or args.width % 64 or args.hidden % 64:
        raise ValueError('positive dimensions; widths must be multiples of 64')
    torch.manual_seed(1996)
    device = 'cuda:0'
    x = torch.randn(args.batch, args.width, device=device, requires_grad=True)
    weights = [(torch.randn(o, i, device=device) * .1).requires_grad_() for o, i in
               ((args.hidden, args.width), (args.hidden, args.width), (args.width, args.hidden))]
    linear = getattr(cuda_qat, args.method)
    def forward(x, gate, up, down):
        return ffn_forward(x, gate, up, down, linear)
    torch.cuda.reset_peak_memory_stats()
    print(json.dumps(dict(event='compile', **vars(args))), flush=True)
    compiled = torch.compile(forward, fullgraph=True)
    params = (x, *weights)
    for _ in range(3):
        y = compiled(*params)
        torch.autograd.grad(y.sum(), params)
    torch.cuda.synchronize()
    print(json.dumps(dict(event='warmup_complete')), flush=True)
    start = time.perf_counter()
    for _ in range(args.steps):
        y = compiled(*params)
        grads = torch.autograd.grad(y.sum(), params)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if not all(bool(torch.isfinite(g).all()) for g in grads): raise RuntimeError('nonfinite gradient')
    print(json.dumps(dict(event='pass', device=torch.cuda.get_device_name(0),
                          elapsed_seconds=elapsed, layer_tokens_per_second=args.steps * args.batch / elapsed,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          **vars(args))), flush=True)


if __name__ == '__main__': main()
