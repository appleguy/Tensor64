"""Bounded, dependency-free SMF type 0/1 adapter for NES-MDB MIDI.

Parses only score-relevant MIDI messages. Does NOT execute pickle data or
depend on NES-MDB's legacy Python-2/VGMPlay installer.
"""
from __future__ import annotations
from bisect import bisect_right
from collections import defaultdict
from .score import MAX_STEPS, RATE, VOICES, validate


class MIDIError(ValueError):
    pass


def _var(data, pos, limit):
    value = 0
    for _ in range(4):
        if pos >= limit:
            raise MIDIError("truncated MIDI varlen")
        b = data[pos]
        pos += 1
        value = (value << 7) | (b & 127)
        if b < 128:
            return value, pos
    raise MIDIError("varlen exceeds four bytes")


def _track(data):
    pos, end, tick, running = 0, len(data), 0, None
    name, events, tempos = "", [], []
    active = defaultdict(list)
    count = 0
    while pos < end:
        count += 1
        if count > 2_000_000:
            raise MIDIError("too many MIDI events")
        delta, pos = _var(data, pos, end)
        tick += delta
        if pos >= end:
            raise MIDIError("truncated MIDI event")
        first = data[pos]
        if first >= 0x80:
            status = first
            pos += 1
            if status < 0xF0:
                running = status
            else:
                running = None
        elif running is not None:
            status = running
        else:
            raise MIDIError("missing running status")
        if status == 0xFF:
            if pos >= end:
                raise MIDIError("truncated meta")
            kind = data[pos]
            pos += 1
            n, pos = _var(data, pos, end)
            if pos + n > end:
                raise MIDIError("truncated meta payload")
            payload = data[pos:pos + n]
            pos += n
            if kind == 3:
                name = payload.decode("latin-1").strip()
            elif kind == 0x51 and n == 3:
                tempo = int.from_bytes(payload, "big")
                if tempo:
                    tempos.append((tick, tempo))
            elif kind == 0x2F:
                break
            continue
        if status in (0xF0, 0xF7):
            n, pos = _var(data, pos, end)
            if pos + n > end:
                raise MIDIError("truncated sysex")
            pos += n
            continue
        kind = status >> 4
        if kind not in (8, 9, 10, 11, 12, 13, 14):
            raise MIDIError("unsupported MIDI status")
        length = 1 if kind in (12, 13) else 2
        if pos + length > end or any(v >= 128 for v in data[pos:pos + length]):
            raise MIDIError("invalid MIDI data byte")
        a = data[pos]
        b = data[pos + 1] if length == 2 else 0
        pos += length
        if kind == 9 and b > 0:
            active[(status & 15, a)].append(tick)
        elif kind == 8 or (kind == 9 and b == 0):
            key = (status & 15, a)
            if active[key]:
                start = active[key].pop(0)
                events.append((start, tick, a))
    for (_, pitch), starts in active.items():
        events.extend((start, tick, pitch) for start in starts)
    return name, events, tempos


def _voice_name(name):
    norm = "".join(c for c in name.upper() if c.isalnum())
    aliases = {
        "P1": "P1", "PULSE1": "P1", "PULSE01": "P1", "SQUARE1": "P1",
        "P2": "P2", "PULSE2": "P2", "PULSE02": "P2", "SQUARE2": "P2",
        "TR": "TR", "TRI": "TR", "TRIANGLE": "TR",
        "NO": "NO", "NOISE": "NO", "PERCUSSION": "NO",
    }
    return aliases.get(norm)


def decode_midi(raw: bytes, *, max_seconds: float = 600):
    """Return (N,4) state rows and diagnostics; no trained-data download.

    Notes in a voice are collapsed monophonically, latest onset wins.
    24 Hz quantization loses subframe timing and velocity/timbre by design.
    """
    if len(raw) > 32 * 1024 * 1024 or len(raw) < 14 or raw[:4] != b"MThd":
        raise MIDIError("not a bounded MIDI file")
    size = int.from_bytes(raw[4:8], "big")
    if size < 6 or len(raw) < 8 + size:
        raise MIDIError("invalid MIDI header")
    fmt = int.from_bytes(raw[8:10], "big")
    num_tracks = int.from_bytes(raw[10:12], "big")
    ppqn = int.from_bytes(raw[12:14], "big")
    if fmt not in (0, 1) or not 0 < num_tracks <= 128 or ppqn & 0x8000 or ppqn == 0:
        raise MIDIError("unsupported SMF format or time division")
    offset = 8 + size
    parsed = []
    for _ in range(num_tracks):
        if offset + 8 > len(raw) or raw[offset:offset + 4] != b"MTrk":
            raise MIDIError("missing MTrk chunk")
        n = int.from_bytes(raw[offset + 4:offset + 8], "big")
        offset += 8
        if n > 32 * 1024 * 1024 or offset + n > len(raw):
            raise MIDIError("invalid track length")
        parsed.append(_track(raw[offset:offset + n]))
        offset += n
    all_tempos = [(0, 500000)]
    all_tempos.extend(t for _, _, ts in parsed for t in ts)
    all_tempos.sort(key=lambda item: item[0])
    ticks, seconds, tempos = [], [], []
    for tick, tempo in all_tempos:
        if ticks and tick == ticks[-1]:
            tempos[-1] = tempo
            continue
        sec = (seconds[-1] + (tick - ticks[-1]) * tempos[-1] / (ppqn * 1e6)) if ticks else 0
        ticks.append(tick)
        seconds.append(sec)
        tempos.append(tempo)

    def time_of(tick):
        i = bisect_right(ticks, tick) - 1
        return seconds[i] + (tick - ticks[i]) * tempos[i] / (ppqn * 1e6)

    notes = []
    for name, events, _ in parsed:
        voice = _voice_name(name)
        if voice is not None:
            for start, end, pitch in events:
                if 1 <= pitch <= 127:
                    start_s, end_s = time_of(start), time_of(end)
                    if start_s >= max_seconds:
                        continue
                    s = max(0, int(round(start_s * RATE)))
                    e = max(s + 1, int(round(min(max_seconds, end_s) * RATE)))
                    notes.append((s, e, VOICES.index(voice), pitch))
    if not notes:
        raise MIDIError("no named NES-MDB P1/P2/TR/NO voice notes")
    nsteps = max(e for _, e, _, _ in notes)
    if nsteps > MAX_STEPS:
        raise MIDIError("score exceeds maximum duration")
    rows = [[0, 0, 0, 0] for _ in range(nsteps)]
    overlaps = 0
    for start, end, v, pitch in sorted(notes, key=lambda a: (a[0], a[2], a[1])):
        for step in range(start, end):
            if rows[step][v] not in (0, pitch):
                overlaps += 1
            rows[step][v] = pitch
    validate(rows)
    return [tuple(x) for x in rows], {"notes": len(notes), "steps": nsteps, "overlap_frames": overlaps, "rate_hz": RATE}
