"""Isolated GPU0 queue probe for compiled Q6 overflow rejection.

CUDA assertions may poison the context; run in a short-lived process only.
"""
import torch
from codesign.numerics_v1.cuda_qat import _checked_q6


def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    check = torch.compile(_checked_q6, fullgraph=True)
    valid = check(torch.tensor([2147483647], dtype=torch.int64, device='cuda'))
    if valid.item() != 2147483647: raise RuntimeError('valid boundary corrupted')
    try:
        check(torch.tensor([2147483648], dtype=torch.int64, device='cuda'))
        torch.cuda.synchronize()
    except RuntimeError as exc:
        message = str(exc)
        if 'assert' not in message.lower() and 'Q6 accumulator overflow' not in message:
            raise
        print('PASS overflow rejected:', message.splitlines()[0], flush=True)
        return
    raise AssertionError('compiled GPU overflow was not rejected')


if __name__ == '__main__': main()
