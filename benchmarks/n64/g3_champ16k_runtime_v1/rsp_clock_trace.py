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

def unwrap_command_windows(groups, commands, cpu_hz, dp_hz):
    """Unwrap within independently bounded commands, without inventing a clock phase.

    Each command must bracket execution in the *same capture*, with a CPU
    observation before enqueue and another after completion. Groups must be
    partitioned in execution order. Clock rates are positive integer Hz; the
    DP clock must independently be known to run continuously in this mode.
    """
    if any(type(x) is not int or x <= 0 for x in (cpu_hz, dp_hz)):
        raise ValueError('invalid clock rates')
    if not isinstance(commands, list) or not commands:
        raise ValueError('command windows missing')
    cursor = 0
    result = []
    for command in commands:
        count = command.get('groups')
        start, end = command.get('cpu_start'), command.get('cpu_end')
        if (type(count) is not int or count <= 0 or
                any(type(x) is not int or not 0 <= x <= 0xffffffff for x in (start, end))):
            raise ValueError('invalid command window')
        if cursor + count > len(groups):
            raise ValueError('command groups exceed capture')
        cpu_delta = (end - start) & 0xffffffff
        if not cpu_delta or cpu_delta * dp_hz >= MODULUS * cpu_hz:
            raise ValueError('CPU command window is empty or at least one DP wrap')
        # Ceiling allows a fractional clock phase at the two observations.
        bound = (cpu_delta * dp_hz + cpu_hz - 1) // cpu_hz
        if bound >= MODULUS:
            raise ValueError('rounded command bound reaches a DP wrap')
        first = groups[cursor]['start_clock']
        previous = 0
        rows = []
        for group in groups[cursor:cursor + count]:
            s = (group['start_clock'] - first) % MODULUS
            e = (group['end_clock'] - first) % MODULUS
            if s < previous or e < s or e > bound:
                raise ValueError('group order or duration exceeds CPU command window')
            rows.append({**group, 'start_relative_ticks': s,
                         'end_relative_ticks': e, 'duration_ticks': e - s})
            previous = e
        result.append({'cpu_start': start, 'cpu_end': end, 'cpu_ticks': cpu_delta,
                       'dp_window_upper_ticks': bound, 'groups': rows})
        cursor += count
    if cursor != len(groups):
        raise ValueError('unassigned group records')
    return {'commands': result, 'dp_wrap_seconds': MODULUS / dp_hz,
            'scope': ('Relative to each command first group only; CPU/DP phase is unknown. '
                      'Requires same-capture pre-enqueue/post-completion windows, a continuous '
                      'DP clock, correct rates, and fewer than 2^32 CPU ticks per window.')}


def parse_captured_windows(text, groups, cpu_hz=46875000, dp_hz=62500000):
    """Parse same-run command brackets and last weight-prefetch stamp per chunk."""
    metas = re.findall(r'^T64RSPTRACE,COMMAND_META,count=(\d+),lost=(\d+)$', text, re.MULTILINE)
    if len(metas) != 1 or int(metas[0][1]):
        raise ValueError('missing or lost command windows')
    commands = []
    for row in re.findall(r'^T64RSPTRACE,COMMAND,index=(\d+),start=(\d+),end=(\d+),groups=(\d+)$', text, re.MULTILINE):
        index, start, end, count = map(int, row)
        if index != len(commands):
            raise ValueError('out-of-order command windows')
        if not end:
            raise ValueError('unset or ambiguous command completion')
        commands.append({'cpu_start': start, 'cpu_end': end, 'groups': count})
    if (len(commands) != int(metas[0][0]) or
            len(commands) != sum(line.startswith('T64RSPTRACE,COMMAND,') for line in text.splitlines())):
        raise ValueError('incomplete command windows')
    result = unwrap_command_windows(groups, commands, cpu_hz, dp_hz)
    chunks = re.findall(r'^T64RSPTRACE,CHUNK,index=(\d+),groups=(\d+),prefetch=([0-9a-fA-F]{8})$', text, re.MULTILINE)
    if len(chunks) != sum(line.startswith('T64RSPTRACE,CHUNK,') for line in text.splitlines()):
        raise ValueError('invalid chunk row')
    cursor = 0
    issues = []
    for i, (index, n, stamp) in enumerate(chunks):
        n = int(n)
        if int(index) != i or not 1 <= n <= 11 or cursor + n > len(groups):
            raise ValueError('invalid chunk')
        if n > 1:
            group = groups[cursor + n - 2]
            tick = int(stamp, 16) & (MODULUS - 1)
            offset = (tick - group['start_clock']) % MODULUS
            if offset > group['duration_mod_ticks']:
                raise ValueError('prefetch stamp outside group')
            issues.append({'group': cursor + n - 2, 'clock': tick,
                           'offset_from_group_start': offset, 'class': 'weight_prefetch_1024',
                           'semantics': 'clock read immediately before SP DMA read-length issue'})
        cursor += n
    if cursor != len(groups):
        raise ValueError('chunk/group count mismatch')
    result['weight_prefetch_issues'] = issues
    return result


CPU_EVENT_KINDS = {2: 'rsp_submit', 4: 'syncpoint_wait', 6: 'cache_writeback', 8: 'checked_add'}
# Kinds 10/11 bracket per-op CPU spans (arg = op id). Ops of different ids may nest (engram contains waits);
# they are reported under 'ops', apart from 'intervals'.
CPU_OP_NAMES = {1: 'head_route_handoff', 2: 'head_input_decode', 3: 'router', 4: 'route_publish', 5: 'token_end',
                6: 'post_final_norm', 7: 'post_logits_head', 8: 'post_logits_argmax', 9: 'sampler_select',
                10: 'sampler_observe', 11: 'engram', 12: 'post_logits_crc', 13: 'post_status_update',
                14: 'post_guard_check', 15: 'post_heap_sample_aux', 16: 'head_sd_token_start',
                17: 'head_pi_fast_set', 18: 'post_pi_fast_clear'}


def parse_cpu_events(text, cpu_hz=46875000):
    """Parse token-127 CPU stamps (CP0 Count) into token span and paired enter/exit intervals.

    Kinds 0/1 bracket the token, 2/3 submit, 4/5 sync wait, 6/7 cache writeback and 8/9 the
    checked CPU tail add, 10/11 per-op spans. Pairs may not nest or interleave; ticks are 32-bit and unwrapped
    in order (each step must be under one wrap).
    """
    metas = re.findall(r'^T64RSPTRACE,CPUEV_META,count=(\d+),lost=(\d+),capacity=(\d+)$', text, re.MULTILINE)
    if len(metas) != 1 or int(metas[0][1]):
        raise ValueError('missing or lost CPU events')
    rows = re.findall(r'^T64RSPTRACE,CPUEV,index=(\d+),kind=(\d+),arg=(\d+),tick=(\d+)$', text, re.MULTILINE)
    if len(rows) != int(metas[0][0]) or len(rows) != sum(l.startswith('T64RSPTRACE,CPUEV,') for l in text.splitlines()):
        raise ValueError('incomplete CPU events')
    if len(rows) < 2:
        raise ValueError('CPU events missing')
    ms = 1000.0 / cpu_hz
    events, open_ev, intervals, open_ops, ops = [], {}, [], {}, []
    elapsed = previous = origin = None
    for i, (index, kind, arg, tick) in enumerate(rows):
        index, kind, arg, tick = int(index), int(kind), int(arg), int(tick)
        if index != i or kind > 11 or tick > 0xffffffff:
            raise ValueError('invalid CPU event')
        if origin is None:
            origin = tick
        elapsed = 0 if previous is None else elapsed + ((tick - previous) & 0xffffffff)
        previous = tick
        events.append({'kind': kind, 'arg': arg, 'ticks': elapsed})
        if kind == 0 and i or kind == 1 and i != len(rows) - 1 or (i == 0) != (kind == 0):
            raise ValueError('token start/end not first/last')
        if kind in (0, 1):
            continue
        if kind in (10, 11):
            if arg not in CPU_OP_NAMES:
                raise ValueError('unknown CPU op')
            if kind == 10:
                if arg in open_ops:
                    raise ValueError('nested CPU op')
                open_ops[arg] = elapsed
            else:
                if arg not in open_ops:
                    raise ValueError('unmatched CPU op exit')
                start = open_ops.pop(arg)
                ops.append({'op': CPU_OP_NAMES[arg], 'arg': arg, 'start_ticks': start,
                            'ticks': elapsed - start, 'ms': (elapsed - start) * ms})
            continue
        base = kind & ~1
        if not kind & 1:
            if base in open_ev:
                raise ValueError('nested CPU event')
            open_ev[base] = (arg, elapsed)
        else:
            if base not in open_ev or open_ev[base][0] != arg:
                raise ValueError('unmatched CPU event exit')
            a, start = open_ev.pop(base)
            intervals.append({'event': CPU_EVENT_KINDS[base], 'arg': arg, 'start_ticks': start,
                              'ticks': elapsed - start, 'ms': (elapsed - start) * ms})
    if open_ev or open_ops or events[-1]['kind'] != 1:
        raise ValueError('unterminated CPU event')
    return {'origin_tick': origin, 'token_ticks': elapsed, 'token_ms': elapsed * ms, 'events': events, 'intervals': intervals, 'ops': ops,
            'scope': 'CP0 Count stamps inside token 127; stamping cost is included in each interval.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--group-log', action='store_true', help='read experimental T64RSPTRACE USB log')
    parser.add_argument('--command-windows', type=Path, help='JSON: cpu_hz, dp_hz, commands with cpu_start, cpu_end and groups')
    parser.add_argument('--captured-windows', action='store_true', help='validate CPU windows and DMA stamps from the same group log')
    args = parser.parse_args()
    result = parse_group_log(args.input.read_text(errors='replace')) if args.group_log else analyze(json.loads(args.input.read_text()))
    if args.command_windows:
        if not args.group_log:
            parser.error('--command-windows requires --group-log')
        windows = json.loads(args.command_windows.read_text())
        result = unwrap_command_windows(result['groups'], windows['commands'], windows['cpu_hz'], windows['dp_hz'])
    if args.captured_windows:
        if not args.group_log or args.command_windows:
            parser.error('--captured-windows requires --group-log and excludes --command-windows')
        result = parse_captured_windows(args.input.read_text(errors='replace'), result['groups'])
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
