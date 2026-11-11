"""Validate coordination records and report paired raw Count differences."""
import json
import re
import statistics
import sys
from pathlib import Path


def verify(raw):
    lines = [s for s in raw.decode('utf8').splitlines() if s.startswith('T64COORD,')]
    if len(lines) != 35 or lines[0:2] != ['T64COORD,BOOT', 'T64COORD,LOADED']:
        raise ValueError('missing records')
    if not re.fullmatch(r'T64COORD,START,reps=31,polls=256,usb=[01],emu=[01]', lines[2]):
        raise ValueError('bad start')
    if not re.fullmatch(r'T64COORD,DONE,errors=0,crc32=[0-9a-f]{8}', lines[-1]):
        raise ValueError('guest failure')
    pattern = re.compile(r'T64COORD,SAMPLE,rep=(\d+),baseline=(\d+):(\d+),launch=(\d+):(\d+),signal=(\d+):(\d+),poll=(\d+):(\d+),empty=(\d+):(\d+),status=(\d+),ok=1')
    values = {'launch_raw': [], 'signal_raw': [], 'baseline_raw': [], 'poll_minus_empty': []}
    for i, line in enumerate(lines[3:-1]):
        m = pattern.fullmatch(line)
        if not m:
            raise ValueError('malformed sample')
        n = list(map(int, m.groups()))
        if n[0] != i or n[-1] & 0x383 != 0x383 or any(x > 0xffffffff for x in n):
            raise ValueError('bad order or status')
        delta = [((n[j+1]-n[j]) & 0xffffffff) for j in (1,3,5,7,9)]
        if any(x >= 0x40000000 for x in delta):
            raise ValueError('invalid Count delta')
        for key, value in zip(values, (delta[1], delta[2], delta[0], delta[3]-delta[4])):
            values[key].append(value)
    return {k: {'median': statistics.median(v), 'min': min(v), 'max': max(v), 'samples': v} for k,v in values.items()}


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1]).read_bytes()), indent=2))
