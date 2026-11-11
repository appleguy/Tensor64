"""Generate uncached store + SYNC completion streams using the CPU harness."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import gen_probe as base


def families():
    return ['storeload_sync_uncached']


def kernel(family,n,role):
    if family != families()[0] or role not in ('case','null') or n<1:
        raise ValueError('invalid case')
    asm=[]; trace=[]
    def emit(text,kind='alu',reads=(),writes=(),address=None,target=None):
        index=len(asm); asm.append(text)
        trace.append(dict(index=index,kind=kind,reads=reads,writes=writes,address=address,branch_taken=target is not None,target=target))
    emit('addu $v0,$a2,$zero',reads=('a2',),writes=('v0',))
    for _ in range(n):
        emit('sw $a2,0($a1)' if role=='case' else 'nop','store' if role=='case' else 'alu',reads=('a2',) if role=='case' else (),address=0 if role=='case' else None)
        emit('sync' if role=='case' else 'nop')
    emit('jr $ra','branch',reads=('ra',),target=-1);emit('nop')
    return asm,trace,7


def generate(out):
    old_f,old_k=base.families,base.kernel
    try:
        base.families=families; base.kernel=kernel; base.generate(out)
    finally:
        base.families,base.kernel=old_f,old_k


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--outdir',type=Path,required=True);generate(parser.parse_args().outdir)
