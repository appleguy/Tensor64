"""RSP adjacent-vs-separated issue experiments, not assumed pairing rules.

Each packet executes two identical useful instructions and two NOPs in both
roles, with the second instruction moved by one slot. VMEM/coprocessor hazards
and scalar result observation are intentionally outside this first sweep.
"""
from cases import Case
from gap_cases import vand
from images import alu, mem


def cases():
    vector=vand(4,1,2)
    operands={'alu':alu('addiu',12,12,1),'load':mem('lw',12,0,0),
              'vu':vand(5,1,2)}
    result=[]
    for name,other in operands.items():
        for reverse in (False,True):
            a,b=(vector,other) if reverse else (other,vector)
            adjacent=(a,b,0,0)*32
            separated=(a,0,b,0)*32
            result.append(Case(f'pair_{name}_{"vu_first" if reverse else "other_first"}',adjacent,separated))
    return result
