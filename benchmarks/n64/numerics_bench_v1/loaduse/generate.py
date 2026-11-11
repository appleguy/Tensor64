"""Generate cached/uncached load-to-use spacing windows with matched controls."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import gen_probe as base


def families():
    return [f'loaduse_gap{gap}_{memory}' for memory in ('cached','uncached') for gap in range(5)]


def kernel(family,n,role):
    if family not in families() or role not in ('case','null') or n<1:
        raise ValueError('invalid load-use case')
    gap=int(family.split('_')[1][3:]); asm=[]; trace=[]
    def emit(text,kind='alu',reads=(),writes=(),address=None,target=None):
        i=len(asm);asm.append(text)
        trace.append(dict(index=i,kind=kind,reads=reads,writes=writes,address=address,
                          branch_taken=target is not None,target=target))
    emit('addu $v0,$a2,$zero',reads=('a2',),writes=('v0',))
    for _ in range(n):
        if role=='case': emit('lw $t0,0($a1)','load',writes=('t0',),address=0)
        else: emit('nop')
        for _ in range(gap): emit('addu $t4,$a2,$zero',reads=('a2',),writes=('t4',))
        if role=='case': emit('addu $v0,$t0,$zero',reads=('t0',),writes=('v0',))
        else: emit('nop')
    emit('jr $ra','branch',reads=('ra',),target=-1);emit('nop')
    return asm,trace,0x1234 if role=='case' else 7


def generate(out):
    old_f,old_k=base.families,base.kernel
    try:
        base.families=families; base.kernel=kernel; base.generate(out)
    finally:
        base.families,base.kernel=old_f,old_k


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--outdir',type=Path,required=True)
    generate(p.parse_args().outdir)
