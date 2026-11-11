"""Fixed-work producer/consumer dependency distance sweep.

For every distance, 16 eight-instruction packets have identical instruction
counts. The control reads v6 instead of the producer destination v4. NOPs
are shifted from after the consumer to between producer and consumer, so
cross-distance differences include scheduling effects, not only RAW stalls.
"""
from cases import Case, vector


def vand(vd, vs, vt):
    if any(not 0 <= x < 32 for x in (vd,vs,vt)): raise ValueError('invalid register')
    return 0x4a000000 | vt << 16 | vs << 11 | vd << 6 | 0x28


def cases():
    result=[]
    producer=vector('vmudh',4,1,2)
    for gap in range(7):
        tail=6-gap
        test=[producer]+[0]*gap+[vand(5,4,3)]+[0]*tail
        control=[producer]+[0]*gap+[vand(5,6,3)]+[0]*tail
        result.append(Case(f'vmudh_vand_gap{gap}',tuple(test*16),tuple(control*16)))
    return result
