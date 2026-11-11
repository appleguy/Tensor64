"""Generate CPU data-load/store windows using the established CPU harness.

Cold mode invalidates once before each timed entry: only the first access in
its repeated same-address body is cold. This is not a per-load miss sweep.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import gen_probe as base


def families():
    return ['dcache_hit','dcache_miss','dcache_uncached',
            'storeload_same_cached','storeload_diff_cached',
            'storeload_same_uncached','storeload_diff_uncached']


_original_kernel=base.kernel


def memory_kernel(family,n,role):
    if family not in families(): raise ValueError('unsupported memory family')
    asm,trace,expected=_original_kernel(family,n,role)
    assert asm[6].startswith('lui $t0,') and all(x.startswith('mtc1 ') for x in asm[7:13])
    asm=asm[:6]+asm[13:]
    trace=[dict(op,index=op['index']-7 if op['index']>=13 else op['index'])
           for op in trace if not 6<=op['index']<13]
    return asm,trace,7 if role == "null" else expected


def generate(out):
    previous_family,previous_kernel=base.families,base.kernel
    try:
        base.families=families; base.kernel=memory_kernel; base.generate(out)
    finally:
        base.families,base.kernel=previous_family,previous_kernel


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--outdir',type=Path,required=True)
    generate(p.parse_args().outdir)
