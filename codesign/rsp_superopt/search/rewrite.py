"""Regression fixture for a disproved four-chain rewrite.

VMUDL in the next unpack *replaces* the previous accumulator. A 48-bit
range bound alone cannot justify joining these chains. Keep the negative
case out of every optimization registry and test it on a deterministic tile.
"""


def rejected_longacc(assembly):
    a = list(assembly)
    heads = [i for i, s in enumerate(a) if s.startswith('vmudh $v28')]
    assert len(heads) == 4, heads
    for i in heads[1:]:                       # chains 2..4 accumulate
        a[i] = a[i].replace('vmudh', 'vmadh', 1)
    merges = [i for i, s in enumerate(a) if s.startswith('vsar $v28, COP2_ACC_MD')]
    assert len(merges) == 3, merges
    # Drop the two 16-K merges with their VADD pair (descending index order).
    for i in merges[1:][::-1]:
        assert a[i+1].startswith('vsar $v31, COP2_ACC_HI'), a[i+1]
        assert a[i+2].startswith('vaddc $v29'), a[i+2]
        assert a[i+3].startswith('vadd  $v30'), a[i+3]
        del a[i:i+4]
    # The first chain's VSAR pair is gone too: the 64-K chain is merged once.
    first = next(i for i, s in enumerate(a) if s.startswith('vsar $v29, COP2_ACC_MD'))
    assert a[first+1].startswith('vsar $v30, COP2_ACC_HI')
    del a[first:first+2]
    # Final merge overwrites the running sum instead of adding to the old one.
    last = next(i for i, s in enumerate(a) if s.startswith('vsar $v28, COP2_ACC_MD'))
    assert a[last+1].startswith('vsar $v31, COP2_ACC_HI')
    assert a[last+2].startswith('vaddc $v29') and a[last+3].startswith('vadd  $v30')
    a[last:last+4] = ['vsar $v29, COP2_ACC_MD', 'vsar $v30, COP2_ACC_HI']
    return a
