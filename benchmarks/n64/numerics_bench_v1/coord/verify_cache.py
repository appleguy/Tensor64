"""Validate cache and 4 KiB SP DMA samples; raw Count, not clock calibrated."""
import re
import statistics


def verify_cache(raw):
    lines = [s for s in raw.decode('utf8').splitlines() if s.startswith('T64CACHE,')]
    if len(lines) != 31:
        raise ValueError('missing cache samples')
    pattern = re.compile(r'T64CACHE,SAMPLE,rep=(\d+),base=(\d+):(\d+),wb=(\d+):(\d+),in=(\d+):(\d+),out=(\d+):(\d+),inv=(\d+):(\d+),ok=1')
    values = {k: [] for k in ('writeback', 'dma_to_dmem', 'dma_from_dmem', 'invalidate')}
    for i, line in enumerate(lines):
        m = pattern.fullmatch(line)
        if not m:
            raise ValueError('malformed cache sample')
        n = list(map(int, m.groups()))
        if n[0] != i or any(x > 0xffffffff for x in n):
            raise ValueError('invalid order or counter')
        d = [((n[j+1]-n[j]) & 0xffffffff) for j in (1,3,5,7,9)]
        if any(x >= 0x40000000 for x in d):
            raise ValueError('invalid Count delta')
        for k, v in zip(values, d[1:]):
            values[k].append(v-d[0])
    return {k: {'median': statistics.median(v), 'min': min(v), 'max': max(v), 'samples': v} for k,v in values.items()}
