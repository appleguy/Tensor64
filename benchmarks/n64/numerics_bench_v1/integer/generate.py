"""Build integer-only case manifest and kernels with the existing CPU harness.

These are HI/LO issue-to-read windows, not inferred ALU latencies. Late-gap
controls retain filler instructions. No physical results are implied.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gen_probe as base


def families():
    return ['alu_chain','alu_independent'] + [f'{op}_{reg}_{gap}'
        for op in ('mult','dmult','div','ddiv') for reg in ('hi','lo')
        for gap in ('early','late')]


_original_kernel=base.kernel


def integer_kernel(family,n,role):
    if family not in families(): raise ValueError('unsupported integer family')
    asm, trace, expected = _original_kernel(family,n,role)
    # The FPU generator unconditionally overwrites t0 with 1.0 and initializes
    # FPRs; integer cases need the 7 and 3 seeds instead. Omit those seven
    # prologue instructions and adjust trace indices, keeping setup symmetric.
    assert asm[6].startswith('lui $t0,') and all(x.startswith('mtc1 ') for x in asm[7:13])
    asm=asm[:6]+asm[13:]
    trace=[dict(op,index=op['index']-7 if op['index']>=13 else op['index'])
           for op in trace if not 6<=op['index']<13]
    return asm,trace,expected


def generate(out):
    previous_family,previous_kernel=base.families,base.kernel
    try:
        base.families=families
        base.kernel=integer_kernel
        base.generate(out)
    finally:
        base.families,base.kernel=previous_family,previous_kernel


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--outdir',type=Path,required=True)
    generate(p.parse_args().outdir)
