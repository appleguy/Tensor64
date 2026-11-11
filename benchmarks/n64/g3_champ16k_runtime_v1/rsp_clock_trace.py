#!/usr/bin/env python3
"""Analyze ordered RSP DP-clock observations, with bounded DMA transitions.

Input is JSON with clock_bits=24, max_gap_ticks (<2**24), lost=0 and an
ordered events array. Each event has tick and kind; group_start/group_end
also have a group ID; dma_sample has busy (0 or 1). dma_issue records the
RSP issue instruction and may carry a class. max_gap_ticks is a capture
contract: the producer must guarantee it independently, including between
commands; the 24-bit counter alone cannot detect a full missed wrap.
This reader does not provide a ROM producer or establish a clock frequency.
"""
import argparse
import json
import re
from pathlib import Path

MODULUS = 1 << 24


def analyze(data):
    if data.get('clock_bits') != 24 or data.get('lost') != 0:
        raise ValueError('expected a lossless 24-bit trace')
    gap = data.get('max_gap_ticks')
    if type(gap) is not int or not 0 <= gap < MODULUS:
        raise ValueError('producer must guarantee a maximum gap below one wrap')
    events = data.get('events')
    if not isinstance(events, list) or not events:
        raise ValueError('events missing')
    previous = None
    elapsed = 0
    active = None
    last_sample = None
    groups, issues, transitions = [], [], []
    for e in events:
        tick = e.get('tick')
        if type(tick) is not int or not 0 <= tick < MODULUS:
            raise ValueError('invalid DP clock value')
        if previous is not None:
            delta = (tick - previous) % MODULUS
            if delta > gap:
                raise ValueError('sample gap exceeds producer guarantee')
            elapsed += delta
        previous = tick
        kind = e.get('kind')
        if kind == 'group_start':
            if active is not None or 'group' not in e:
                raise ValueError('overlapping or unidentified group')
            active = (e['group'], elapsed)
        elif kind == 'group_end':
            if active is None or e.get('group') != active[0]:
                raise ValueError('unmatched group end')
            groups.append({'group': active[0], 'start': active[1], 'end': elapsed,
                           'duration_ticks': elapsed - active[1]})
            active = None
        elif kind == 'dma_issue':
            issues.append({'tick': elapsed, 'class': e.get('class')})
        elif kind == 'dma_sample':
            busy = e.get('busy')
            if type(busy) is not int or busy not in (0, 1):
                raise ValueError('invalid DMA busy sample')
            if last_sample is not None and last_sample[1] != busy:
                transitions.append({'from_busy': last_sample[1], 'to_busy': busy,
                                    'after_tick': last_sample[0], 'by_tick': elapsed,
                                    'uncertainty_ticks': elapsed - last_sample[0]})
            last_sample = (elapsed, busy)
        else:
            raise ValueError(f'unknown event kind: {kind!r}')
    if active is not None:
        raise ValueError('unfinished group')
    return {'clock_bits': 24, 'max_gap_ticks_contract': gap, 'groups': groups,
            'dma_issues': issues, 'dma_sample_transitions': transitions,
            'scope': ('Group timestamps and issue timestamps mark instrumented instructions; '
                      'busy transitions are sampled bounds, may contain missed transitions, '
                      'and do not identify individual queued DMA completions. '
                      'Unwrapping requires the producer gap guarantee.')}



def parse_group_log(text, expected=27232):
    """Read experimental GROUP records without inventing cross-group wraps."""
    meta = re.findall(r'^T64RSPTRACE,META,count=(\d+),capacity=(\d+),expected=(\d+)$',
                      text, re.MULTILINE)
    if len(meta) != 1:
        raise ValueError('missing or duplicate RSP trace metadata')
    count, capacity, declared = map(int, meta[0])
    if declared != expected or count != expected or count > capacity:
        raise ValueError('incomplete or unexpected group trace')
    lines = [line for line in text.splitlines() if line.startswith('T64RSPTRACE,GROUP,')]
    if len(lines) != count:
        raise ValueError('group record count mismatch')
    records = []
    for index, line in enumerate(lines):
        m = re.fullmatch(r'T64RSPTRACE,GROUP,index=(\d+),start=([0-9a-fA-F]{8}),end=([0-9a-fA-F]{8})', line)
        if not m or int(m[1]) != index:
            raise ValueError('invalid or out-of-order group record')
        start, end = int(m[2], 16), int(m[3], 16)
        if (start | end) & 0xfc000000:
            raise ValueError('invalid status or incomplete record')
        records.append({'index': index, 'start_clock': start & 0xffffff,
                        'end_clock': end & 0xffffff,
                        'duration_mod_ticks': (end - start) & 0xffffff,
                        'start_busy': bool(start & 0x1000000),
                        'start_full': bool(start & 0x2000000),
                        'end_busy': bool(end & 0x1000000),
                        'end_full': bool(end & 0x2000000)})
    return {'groups': records, 'count': count,
            'scope': ('24-bit duration modulo one wrap; true duration requires an independent '
                      'under-one-wrap bound. Status is sampled after each clock read. '
                      'No cross-group time origin or DMA issue/completion edge is provided.')}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--group-log', action='store_true', help='read experimental T64RSPTRACE USB log')
    args = parser.parse_args()
    result = parse_group_log(args.input.read_text(errors='replace')) if args.group_log else analyze(json.loads(args.input.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
