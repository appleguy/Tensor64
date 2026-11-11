"""Verify Count-spin DMA completion brackets and retain observed variability."""
import re
import statistics
import zlib


def verify(raw):
    lines = raw.splitlines(keepends=True)
    ids = [i for i, line in enumerate(lines) if line.startswith(b'T64DMA,')]
    if not ids or ids != list(range(ids[0], ids[-1] + 1)):
        raise ValueError('missing or interleaved transcript')
    lines = lines[ids[0]:ids[-1] + 1]
    if len(lines) != 182 or lines[0] != b'T64DMA,START,reps=9,sizes=10\n':
        raise ValueError('wrong size or header')
    end = re.fullmatch(rb'T64DMA,DONE,samples=180,errors=0,crc32=([0-9a-f]{8})\n', lines[-1])
    if not end or int(end.group(1), 16) != zlib.crc32(b''.join(lines[:-1])):
        raise ValueError('CRC or guest failure')
    pattern = re.compile(rb'T64DMA,SAMPLE,seq=(\d+),rep=(\d+),size=(\d+),dir=([01]),lower=(\d+),upper=(\d+),ok=1\n')
    values = {}
    for seq, line in enumerate(lines[1:-1]):
        m = pattern.fullmatch(line)
        if not m:
            raise ValueError('malformed sample')
        ix, rep, size, direction, lower, upper = map(int, m.groups())
        if (ix, rep, size, direction) != (seq, seq//20, 8 << ((seq%20)//2), seq%2):
            raise ValueError('incorrect sample/order')
        if lower >= 4096 or not 0 < upper < 4096:
            raise ValueError('invalid counter')
        values.setdefault((size, direction), []).append((lower, upper))
    return [{'size': size, 'direction': 'from_dmem' if direction else 'to_dmem',
             'median_lower_count': statistics.median(a for a, b in samples),
             'median_upper_count': statistics.median(b for a, b in samples),
             'min_lower_count': min(a for a, b in samples),
             'max_upper_count': max(b for a, b in samples), 'samples': samples}
            for (size, direction), samples in sorted(values.items())]
