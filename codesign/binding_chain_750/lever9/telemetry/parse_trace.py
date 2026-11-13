#!/usr/bin/env python3
"""Validate the proposed staged trace interchange, not raw console output.

This is a preparation-only contract: no current ROM emits it. Timestamps are
per-producer CP0 counts, not a merged ordering or exclusive service times.
"""
import argparse
import json
import re

TOKENS = (16, 17, 18, 19, 112, 113, 114, 115)
CAPACITY = {'main': 1200, 'irq': 256}  # probe.h; linked highwater remains unproven
HARD_LIMIT = 8357228
HEX = re.compile(r'^[0-9a-f]{64}$')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(trace, expected_identity, expected_tokens):
    require(trace.get('schema') == 'lever9-staged-trace-v1', 'schema')
    identity = trace.get('identity')
    require(isinstance(identity, dict) and identity == expected_identity, 'identity mismatch')
    require(identity.get('arm') in ('A', 'B') and identity.get('mode') == 'stamp', 'arm/mode')
    for name in ('source_sha256', 'rom_sha256', 'telemetry_sha256'):
        require(isinstance(identity.get(name), str) and HEX.fullmatch(identity[name]), name)
    require(isinstance(expected_tokens, list) and len(expected_tokens) == 128, 'expected tokens')
    require(all(isinstance(t, dict) and t.get('index') == n and type(t.get('id')) is int and isinstance(t.get('crc'), str) and re.fullmatch(r'[0-9a-fA-F]{8}', t['crc']) for n, t in enumerate(expected_tokens)), 'expected token format/order')
    require(trace.get('tokens') == expected_tokens, '128 token IDs/CRC mismatch')
    require(trace.get('guards') == list(range(255)), 'missing/duplicate/out-of-order guards')
    result = trace.get('result', {})
    require(result.get('errors') == 0 and result.get('mismatches') == 0, 'runtime errors')
    require(result.get('fifo_ok') is True and result.get('ownership_ok') is True, 'FIFO/ownership')
    require(result.get('max_pi_in_flight') == 1 and result.get('pi_in_flight_end') == 0, 'PI accounting')
    peak = result.get('highwater_bytes')
    require(type(peak) is int and 0 < peak <= HARD_LIMIT, 'highwater')
    records = trace.get('records')
    require(isinstance(records, dict) and set(records) == {'main', 'irq'}, 'producer partitions')
    groups = {}
    for producer, rows in records.items():
        require(isinstance(rows, list) and len(rows) <= CAPACITY[producer], 'capacity')
        require(trace.get('lost', {}).get(producer) == 0, 'lost records')
        last_tick = None
        for seq, row in enumerate(rows):
            require(type(row) is dict and row.get('seq') == seq, 'sequence gap/duplicate')
            require(type(row.get('offset')) is int and row['offset'] == seq * 32, 'record alignment/offset')
            tick = row.get('tick')
            require(type(tick) is int and 0 <= tick < 2**32, 'tick')
            if last_tick is not None:
                require((tick - last_tick) % 2**32 < 2**31, 'out-of-order tick / ambiguous wrap')
            last_tick = tick
            for key in ('pi_status', 'sp_status', 'irq_status'):
                require(type(row.get(key)) is int and 0 <= row[key] < 2**32, key)
            if producer == 'irq':
                require(row.get('event') == 'irq', 'unexpected IRQ record')
                continue
            token, load, phase, event = (row.get(k) for k in ('token', 'load', 'phase', 'event'))
            require(type(token) is int and token in TOKENS and type(load) is int and 0 <= load < 10, 'token/load')
            phases = ('shared', 'expert') if identity['arm'] == 'A' else ('q', 't', 'expert')
            require(phase in phases and event in ('eligible', 'issue', 'done', 'final_reader', 'poll'), 'phase/event')
            key = (token, load, phase)
            groups.setdefault(key, []).append((event, tick))
    phases = ('shared', 'expert') if identity['arm'] == 'A' else ('q', 't', 'expert')
    require(len(groups) == len(TOKENS) * 10 * len(phases), 'missing phase')
    intervals = []
    for key, samples in groups.items():
        events = [event for event, _ in samples]
        require(len(events) == 5 and set(events) == {'eligible', 'issue', 'done', 'final_reader', 'poll'}, 'missing/duplicate event')
        require(events.index('eligible') < events.index('issue') < events.index('done'), 'transfer order')
        ticks = dict(samples)
        durations = [(ticks[b] - ticks[a]) % 2**32 for a, b in
                     (('eligible', 'issue'), ('issue', 'done'))]
        require(all(d < 2**31 for d in durations), 'ambiguous transfer interval')
        intervals.append(dict(token=key[0], load=key[1], phase=key[2],
                              eligibility_to_issue_ticks=durations[0],
                              issue_to_done_ticks=durations[1]))
        # Poll may precede final reader; neither establishes exclusive service.
    return {'groups': len(groups), 'main_records': len(records['main']),
            'irq_records': len(records['irq']), 'intervals': intervals}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace'); p.add_argument('identity'); p.add_argument('expected_tokens')
    a = p.parse_args()
    with open(a.trace) as f: trace = json.load(f)
    with open(a.identity) as f: identity = json.load(f)
    with open(a.expected_tokens) as f: tokens = json.load(f)
    print(json.dumps(validate(trace, identity, tokens), sort_keys=True))


if __name__ == '__main__':
    main()
