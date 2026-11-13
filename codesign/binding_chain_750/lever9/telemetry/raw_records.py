#!/usr/bin/env python3
"""Decode quiescent wire.h records, not a complete console capture format.

Partition, arm, count and loss must come from a separately authenticated frame;
this decoder cannot infer quiescence, build identity, or cross-writer order.
"""
import struct

RECORD = struct.Struct('>8I')
CAPACITY = {'main': 1200, 'irq': 256}
TOKENS = frozenset((16, 17, 18, 19, 112, 113, 114, 115))
PHASE = {1: 'shared', 2: 'q', 3: 't', 4: 'expert'}
EVENT = {1: 'eligible', 2: 'issue', 3: 'done', 4: 'final_reader', 5: 'poll', 6: 'irq'}


def decode(data, partition, arm, lost):
    if partition not in CAPACITY or arm not in ('A', 'B') or type(lost) is not int or lost != 0:
        raise ValueError('partition, arm or loss')
    if len(data) % RECORD.size or len(data) // RECORD.size > CAPACITY[partition]:
        raise ValueError('length or capacity')
    rows, last = [], None
    for offset in range(0, len(data), RECORD.size):
        seq, tick, token, key, pi, sp, mi, reserved = RECORD.unpack_from(data, offset)
        load, phase, event = key & 15, (key >> 4) & 7, (key >> 7) & 7
        if seq != len(rows) or reserved or key >> 10 or token not in TOKENS:
            raise ValueError('sequence, reserved, key or token')
        if last is not None and (tick - last) % (1 << 32) >= (1 << 31):
            raise ValueError('out-of-order or ambiguous CP0 tick')
        last = tick
        if partition == 'irq':
            valid = load == 0 and phase == 0 and event == 6
        else:
            valid = load < 10 and phase in ((1, 4) if arm == 'A' else (2, 3, 4)) and 1 <= event <= 5
        if not valid:
            raise ValueError('invalid key for partition/arm')
        rows.append(dict(seq=seq, offset=offset, tick=tick, token=token, load=load,
                         phase=PHASE.get(phase), event=EVENT[event], pi_status=pi,
                         sp_status=sp, irq_status=mi))
    return rows
