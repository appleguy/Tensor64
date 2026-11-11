"""Paired CPU D-cache operation windows; each operation has a priming access.

Dirty variants store the existing fixture value. Priming and repeated cache
refills are inside the window in both roles; this is not isolated CACHE latency.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import gen_probe as base

OPS={'hit_wb':0x19,'hit_inv':0x11,'hit_wbinv':0x15,'index_wbinv':0x01}


def families():
    return [f'cacheop_{op}_{state}' for op in OPS for state in ('clean','dirty')]


def kernel(family,n,role):
    if family not in families() or role not in ('case','null') or n<1: raise ValueError('invalid case')
    op,state=family[len('cacheop_'):].rsplit('_',1); asm=[];trace=[]
    def emit(text,kind='alu',reads=(),writes=(),address=None,target=None):
        i=len(asm);asm.append(text);trace.append(dict(index=i,kind=kind,reads=reads,writes=writes,address=address,branch_taken=target is not None,target=target))
    emit('addu $v0,$a2,$zero',reads=('a2',),writes=('v0',))
    emit('addiu $t4,$zero,0x1234',writes=('t4',))
    for _ in range(n):
        if state=='clean': emit('lw $t0,0($a1)','load',writes=('t0',),address=0)
        else: emit('sw $t4,0($a1)','store',reads=('t4',),address=0)
        emit(f'cache 0x{OPS[op]:02x},0($a1)' if role=='case' else 'nop', 'cache' if role=='case' else 'alu',address=0 if role=='case' else None)
    emit('jr $ra','branch',reads=('ra',),target=-1);emit('nop')
    return asm,trace,7


def generate(out):
    old_f,old_k=base.families,base.kernel
    try: base.families=families; base.kernel=kernel; base.generate(out)
    finally: base.families,base.kernel=old_f,old_k


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--outdir',type=Path,required=True);generate(p.parse_args().outdir)
