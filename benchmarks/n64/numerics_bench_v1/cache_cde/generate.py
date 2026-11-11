"""Paired full-line create-dirty-exclusive versus normal store allocation.

Both roles write back/invalidate first, then overwrite all four words of the
aligned 16-byte line with the preexisting fixture value; role differs only in
CACHE 0x0d versus NOP. Repeated writeback/refill costs are in the interval.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import gen_probe as base


def families(): return ['cde_full_line']


def kernel(family,n,role):
    if family not in families() or role not in ('case','null') or n<1: raise ValueError('invalid case')
    asm=[];trace=[]
    def emit(text,kind='alu',reads=(),writes=(),address=None,target=None):
        i=len(asm);asm.append(text);trace.append(dict(index=i,kind=kind,reads=reads,writes=writes,address=address,branch_taken=target is not None,target=target))
    emit('addu $v0,$a2,$zero',reads=('a2',),writes=('v0',))
    emit('addiu $t4,$zero,0x1234',writes=('t4',))
    for _ in range(n):
        emit('cache 0x15,0($a1)','cache',address=0)
        emit('cache 0x0d,0($a1)' if role=='case' else 'nop','cache' if role=='case' else 'alu',address=0 if role=='case' else None)
        for off in (0,4,8,12):emit(f'sw $t4,{off}($a1)','store',reads=('t4',),address=off)
    emit('jr $ra','branch',reads=('ra',),target=-1);emit('nop')
    return asm,trace,7


def generate(out):
    old_f,old_k=base.families,base.kernel
    try: base.families=families; base.kernel=kernel; base.generate(out)
    finally: base.families,base.kernel=old_f,old_k


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--outdir',type=Path,required=True);generate(p.parse_args().outdir)
