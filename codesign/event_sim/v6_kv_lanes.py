"""Integer lane checks for 64-wide grouped attention. No model or quality run."""
import argparse
from itertools import product
import json
from pathlib import Path
from random import Random

from .tinybrain_v6 import LAYERS, WIDTH

DIM, CACHE_HEADS, CTX = 64, 4, 128


def signed(value, bits):
    hi = 1 << (bits - 1)
    return (value + hi) % (2 * hi) - hi


def dot(pairs, value=False):
    """Match the signed-H kernels' 16-term chunks and carry propagation."""
    if not 0 < len(pairs) <= (CTX if value else DIM):
        raise ValueError("unsupported dot length")
    lo = hi = 0
    for start in range(0, len(pairs), 16):
        acc = 0
        for code, operand in pairs[start:start+16]:
            if not (-128 <= code <= 127 and (0 if value else -32767) <= operand <= 32767):
                raise ValueError("bad code or operand")
            packed = signed(code << 8, 16)
            unpacked = signed((packed * 256) >> 16, 16)  # VMUDM returns middle
            acc = signed(acc + ((unpacked * operand) << 16), 48)
        # VSAR MD then HI. Low word wraps and VCO supplies carry to VADD.
        low_sum = lo + ((acc >> 16) & 0xffff)
        hi = min(32767, max(-32768, hi + (acc >> 32) + (low_sum >> 16)))
        lo = low_sum & 0xffff
    return hi * 65536 + lo


def fractional(pairs):
    """Alternative using LPV and an unshifted signed operand. All three slices."""
    acc = 32768
    for a,b in pairs:
        acc = signed(acc + 2 * (a << 8) * b, 48)
    return signed(acc - 32768, 48) >> 9


def storage(context):
    if type(context) is not int or context < 1:
        raise ValueError("invalid context")
    rows = 2 * LAYERS * CACHE_HEADS * context
    return dict(binary16=rows*DIM*2, codes=rows*DIM, fp32_scale=4*rows,
                total_fp32_scale=rows*(DIM+4), total_fp16_scale=rows*(DIM+2),
                fp16_scale_one_bank=rows//2*(3*DIM+2))


def proof():
    """Include -128 for full signed-byte range, even though packing clips at -127."""
    rng = Random(8128)
    tests = 0
    def check(row, av):
        exact = sum(a*b for a,b in row)
        if dot(row,av) != exact or fractional(row) != exact:
            raise ValueError("signed reconstruction changed a dot")
    limits = {}
    for name,av,n,limit in (("prior_q",False,DIM,8191), ("wide_q",False,DIM,32767),
                            ("weights",True,CTX,32767)):
        limits[name] = dict(terms=n, operand=limit, symmetric=n*127*limit,
                            full_byte=n*128*limit, shifted_acc=n*128*limit << 16)
        if n*128*limit >= 2**31:
            raise ValueError("dot no longer fits")
        lower = 0 if av else -limit
        for code,operand in product(range(-128,128), sorted({lower,0,1,limit-1,limit})):
            check([(code,operand)]*n,av)
            tests += 1
        for count in range(1,n+1):
            pairs = [(rng.randint(-128,127),rng.randint(lower,limit)) for _ in range(count)]
            check(pairs,av)
            check(pairs+[(0,0)]*(n-count),av)
            tests += 2
    if WIDTH//DIM != 3*CACHE_HEADS:
        raise ValueError("wrong GQA grouping")
    result = dict(scope="Host arithmetic and storage only. No model logits or timing.",
                  bounds=limits, storage={str(n):storage(n) for n in (128,384)},
                  head_mapping=[h//3 for h in range(WIDTH//DIM)], dots=tests)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics",type=Path)
    args = parser.parse_args()
    report = proof()
    metrics = dict(dots=report["dots"], **report["storage"]["128"])
    metrics.update({k+"_max":b["full_byte"] for k,b in report["bounds"].items()})
    args.metrics.write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(report,indent=2))
