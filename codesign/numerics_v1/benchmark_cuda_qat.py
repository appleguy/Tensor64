"""GPU0-queue benchmark: compare candidate forward bits/STE to CPU C-tested QAT.

Run only under the GPU0 queue with CUDA_VISIBLE_DEVICES=0. Optional --dev-rows
points to a .pt CPU float32 2-D activation tensor; random cases are always run.
"""
import argparse
import json
import time
import torch
from codesign.numerics_v1 import cuda_qat, shared_qat


def same(a, b):
    return torch.equal(a.detach().cpu().contiguous().view(torch.int32),
                       b.detach().cpu().contiguous().view(torch.int32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dev-rows')
    parser.add_argument('--dev-weight', help='optional float32 matrix paired with DEV rows')
    parser.add_argument('--methods', nargs='+', choices=('linear_fp64_ste', 'linear_int8_ste', 'linear_batched_fp64_ste', 'linear_chunk_ste'), default=['linear_fp64_ste', 'linear_int8_ste', 'linear_batched_fp64_ste', 'linear_chunk_ste'])
    parser.add_argument('--cols', nargs='+', type=int, default=[64, 68, 512, 704])
    args = parser.parse_args()
    if args.dev_weight and not args.dev_rows: parser.error('--dev-weight requires --dev-rows')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.manual_seed(1996)
    cases = [(f'random-{cols}', torch.randn(32, cols)) for cols in args.cols]
    if args.dev_rows:
        x = torch.load(args.dev_rows, map_location='cpu', weights_only=True)
        if x.ndim != 2 or x.dtype != torch.float32: raise ValueError('expected 2D f32 DEV activations')
        cases.append(('dev', x))
    records = []
    for name, x in cases:
        cols = x.shape[-1]
        if name == 'dev' and args.dev_weight:
            w = torch.load(args.dev_weight, map_location='cpu', weights_only=True)
            if w.ndim != 2 or w.dtype != torch.float32 or w.shape[1] != cols:
                raise ValueError('expected compatible 2D f32 DEV weight')
        else:
            w = torch.randn(64, cols) * 0.1
        expected = shared_qat.linear_ste_from_weight(x, w)
        gx = x.cuda().requires_grad_()
        gw = w.cuda().requires_grad_()
        for method in args.methods:
            print(json.dumps(dict(event='start', case=name, method=method)), flush=True)
            fn = getattr(cuda_qat, method)
            compiled = torch.compile(fn, fullgraph=True)
            for mode, func in (('eager', fn), ('compiled', compiled)):
                output = func(gx, gw)
                if not same(output, expected): raise AssertionError(f'{name} {method} {mode} bit mismatch')
            gradients = torch.autograd.grad(output.sum(), (gx, gw))
            cpu_x = x.clone().requires_grad_(); cpu_w = w.clone().requires_grad_()
            reference_gradients = torch.autograd.grad(shared_qat.linear_ste_from_weight(cpu_x, cpu_w).sum(), (cpu_x, cpu_w))
            for actual, reference in zip(gradients, reference_gradients):
                torch.testing.assert_close(actual.cpu(), reference, rtol=1e-4, atol=1e-4)
            for _ in range(3): compiled(gx, gw)
            torch.cuda.synchronize(); start = time.perf_counter()
            for _ in range(20): compiled(gx, gw)
            torch.cuda.synchronize()
            record = dict(case=name, method=method, milliseconds=(time.perf_counter()-start)*50)
            records.append(record)
            print(json.dumps(dict(event='pass', **record)), flush=True)
        print(json.dumps(dict(event='start', case=name, method='kv')), flush=True)
        kv = cuda_qat.kv_ste(gx)
        if not same(kv, shared_qat.kv_ste(x)): raise AssertionError(f'{name} KV eager bit mismatch')
        if not same(torch.compile(cuda_qat.kv_ste, fullgraph=True)(gx), shared_qat.kv_ste(x)):
            raise AssertionError(f'{name} KV compiled bit mismatch')
        print(json.dumps(dict(event='pass', case=name, method='kv')), flush=True)
    print(json.dumps(dict(device=torch.cuda.get_device_name(0), dev_rows=bool(args.dev_rows), dev_weight=bool(args.dev_weight), records=records)), flush=True)


if __name__ == '__main__': main()
