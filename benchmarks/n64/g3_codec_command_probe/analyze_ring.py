"""Summarize CPU-observed PI/consumer windows; these are not RSP service times."""
import json
import sys
from pathlib import Path


def analyze(path):
    lines = Path(path).read_text(errors='replace').splitlines()
    records = [dict(part.split('=', 1) for part in line.split(',')[2:])
               for line in lines if line.startswith('T64IRQ,RING,')]
    if len(records) != 20 or any(r['ok'] != '1' for r in records):
        raise ValueError('expected 20 successful record observations')
    origin = int(records[0]['pi_start'])
    def unwrap(value):
        value = (int(value)-origin) & 0xffffffff
        if value >= 0x80000000:
            raise ValueError('ring observation exceeds unambiguous Count window')
        return value
    transfers = []
    consumers = []
    for i, r in enumerate(records):
        if int(r['index']) != i or int(r['slot']) != i%3 or int(r['record']) != i%2:
            raise ValueError('ring order mismatch')
        ps, pe, cs, ce = (unwrap(r[k]) for k in
                           ('pi_start','pi_end','consumer_start','consumer_end'))
        if not ps < pe <= cs < ce:
            raise ValueError('invalid PI or consumer window')
        transfers.append((ps,pe))
        consumers.append((cs,ce))
    for intervals in (transfers, consumers):
        if any(a[1] > b[0] for a,b in zip(intervals, intervals[1:])):
            raise ValueError('same-resource windows overlap')
    overlap = sum(max(0,min(pe,ce)-max(ps,cs))
                  for ps,pe in transfers for cs,ce in consumers)
    return {'scope':'CPU Count observations; PI issue/IRQ bounds; consumer includes CPU marshalling, RSP queue and output checks; not exclusive RSP or SP DMA',
            'records':len(records), 'pi_observed_ticks':sum(b-a for a,b in transfers),
            'consumer_wall_ticks':sum(b-a for a,b in consumers),
            'observed_window_intersection_ticks':overlap}


if __name__ == '__main__':
    if len(sys.argv)!=2:
        raise SystemExit('usage: analyze_ring.py <guest-log>')
    print(json.dumps(analyze(sys.argv[1]), indent=2))
