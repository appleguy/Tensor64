#!/usr/bin/env python3
"""Directional PI v2 extrapolation, not a measured five-cycle result.

The byte-dependent cost alone scales by 5/6; the fitted per-request
intercept is unchanged. Wall-time extrapolation assumes a serialized,
non-overlapped PI share of the supplied baseline token time.
"""
import argparse

CP0_HZ = 46_875_000

def project(byte_count, requests, baseline_ms):
    if byte_count < 0 or requests < 0 or baseline_ms <= 0:
        raise ValueError('bytes and requests must be nonnegative; baseline must be positive')
    setup = 57.967 * requests
    data = 2.407765 * byte_count
    stock = (setup + data) * 1000 / CP0_HZ
    fast = (setup + data * 5 / 6) * 1000 / CP0_HZ
    if stock > baseline_ms:
        raise ValueError('PI service exceeds serialized baseline')
    return stock, fast, baseline_ms - stock + fast

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bytes', type=int, default=13_786_880)
    p.add_argument('--requests', type=int, required=True)
    p.add_argument('--baseline-ms', type=float, default=817.8)
    a = p.parse_args()
    stock, fast, total = project(a.bytes, a.requests, a.baseline_ms)
    print(f'PI stock={stock:.3f} ms fast={fast:.3f} ms; serialized share={stock/a.baseline_ms:.2%}; token={total:.3f} ms (hypothetical)')
