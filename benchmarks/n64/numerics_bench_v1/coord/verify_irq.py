"""Validate CPU request to RSP-origin SP interrupt handler Count brackets.

The bracket includes signal delivery and RSP polling, not just interrupt entry.
"""
import re
import statistics


def verify_irq(raw):
    lines = [s for s in raw.decode('utf8').splitlines() if s.startswith('T64IRQ,')]
    if len(lines) != 31:
        raise ValueError('missing IRQ samples')
    pattern = re.compile(r'T64IRQ,SAMPLE,rep=(\d+),start=(\d+),end=(\d+),ready=1,seen=1,halted=1')
    samples=[]
    for i, line in enumerate(lines):
        m=pattern.fullmatch(line)
        if not m:
            raise ValueError('bad IRQ sample')
        rep,start,end=map(int,m.groups())
        if rep!=i or start>0xffffffff or end>0xffffffff:
            raise ValueError('bad IRQ sequence or counter')
        d=(end-start) & 0xffffffff
        if not 0<d<0x40000000:
            raise ValueError('bad IRQ delta')
        samples.append(d)
    return {'median': statistics.median(samples), 'min': min(samples), 'max': max(samples), 'samples': samples}
