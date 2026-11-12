"""General-MIDI to four-voice NES-MDB reduction (SMF -> named 4-track SMF).

Maps any SMF type 0/1 file with unnamed or instrument-named tracks to the
four NES-MDB voices so the output feeds midi.decode_midi and dataset.py
unchanged: P1 = highest melodic line, P2 = second melodic line,
TR = lowest melodic line (bass), NO = percussion collapsed to noise hits.

Stated deterministic rules
-------------------------
* Voices hold one note at a time (skyline per voice). Candidates are kept
  in priority order (longer duration, then higher pitch, then earlier
  onset, then source (track, channel) order); a candidate is dropped when
  it overlaps an already kept note.
* A melodic line is the notes on one (track, channel) pair. Lines are
  ranked by median MIDI pitch, ascending, ties broken by (track, channel)
  order. With one line it becomes P1; with two, higher -> P1 and lower ->
  TR; with three or more, highest -> P1, second highest -> P2, lowest ->
  TR and all middle lines are dropped.
* Percussion: MIDI channel 10 (index 9) and any track whose name
  normalizes to a drum alias map to NO; their key numbers are kept as
  symbolic noise codes.
* Time: tempo events and PPQN are copied from the source, so seconds match
  decode_midi's own tempo map. When the piece runs past max_seconds the cut
  tick is resolved in ONE pass over the sorted tempo segments (no
  bisection, no per-note timing search); notes starting at or past the cut
  are dropped and longer notes are clipped at the cut.
* Output is SMF type 1: one conductor track plus the voice tracks
  (pitches 1..127 only, fixed velocity, no channel pressure, no sysex).

Per file this is O(notes log notes) time and O(notes) space.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right, insort

from .midi import MIDIError, decode_midi

DRUM_ALIASES = {"NO", "NOISE", "PERCUSSION", "DRUM", "DRUMS", "DRUMSET", "DRUM SET", "PERC"}
VOICE_EMIT = (("P1", 0), ("P2", 1), ("TR", 2), ("NO", 9))
DEFAULT_TEMPO = 500_000
MAX_EVENTS = 2_000_000


class ReductionError(ValueError):
    pass


def _varlen(data, pos, limit):
    value = 0
    for _ in range(4):
        if pos >= limit:
            raise MIDIError("truncated MIDI varlen")
        b = data[pos]
        pos += 1
        value = (value << 7) | (b & 128 - 1)
        if b < 128:
            return value, pos
    raise MIDIError("varlen exceeds four bytes")


def _write_varlen(value):
    out = bytearray([value & 0x7F])
    value >>= 7
    while value:
        out.insert(0, (value & 0x7F) | 0x80)
        value >>= 7
    return bytes(out)


def _parse_track(data):
    """Return (name, tempos, notes); notes are (chan, pitch, start, end, program)."""
    pos, end, tick, running = 0, len(data), 0, None
    name = ""
    tempos = []
    active = {}
    notes = []
    programs = {}
    count = 0
    while pos < end:
        count += 1
        if count > MAX_EVENTS:
            raise MIDIError("too many MIDI events")
        delta, pos = _varlen(data, pos, end)
        tick += delta
        if pos >= end:
            raise MIDIError("truncated MIDI event")
        first = data[pos]
        if first >= 0x80:
            status = first
            pos += 1
            running = status if status < 0xF0 else None
        elif running is not None:
            status = running
        else:
            raise MIDIError("missing running status")
        if status == 0xFF:
            if pos >= end:
                raise MIDIError("truncated meta")
            kind = data[pos]
            pos += 1
            n, pos = _varlen(data, pos, end)
            if pos + n > end:
                raise MIDIError("truncated meta payload")
            pos += n
            if kind == 3:
                name = data[pos - n:pos].decode("latin-1").strip()
            elif kind == 0x51 and n == 3:
                tempo = int.from_bytes(data[pos - 3:pos], "big")
                if tempo:
                    tempos.append((tick, tempo))
            elif kind == 0x2F:
                break
            continue
        if status in (0xF0, 0xF7):
            n, pos = _varlen(data, pos, end)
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
        chan = status & 15
        if kind == 9 and b > 0:
            active.setdefault((chan, a), []).append(tick)
            programs[(chan, a)] = programs.get((chan, None), 0)
        elif kind == 8 or (kind == 9 and b == 0):
            key = (chan, a)
            if active.get(key):
                notes.append((chan, a, active[key].pop(0), tick, programs.get(key, 0)))
        elif kind == 12:
            programs[(chan, None)] = a
    return name, tempos, notes + [
        (c, p, s, tick, programs.get((c, p), 0)) for (c, p), ss in active.items() for s in ss
    ]


def _tempo_segments(tempos):
    """Merged (tick, us_per_quarter) breakpoints; same-tick tempo replaces rate."""
    segs = [(0, DEFAULT_TEMPO)]
    for tick, tempo in sorted(tempos, key=lambda t: t[0]):
        if tick < 0:
            continue
        if tick == segs[-1][0]:
            segs[-1] = (tick, tempo)
        else:
            segs.append((tick, tempo))
    return segs


def _time_of(segs, ppqn):
    ticks = [s[0] for s in segs]
    seconds = [0.0]
    rates = [segs[0][1]]
    for k in range(1, len(segs)):
        seconds.append(seconds[-1]
                       + (ticks[k] - ticks[k - 1]) * rates[-1] / (ppqn * 1e6))
        rates.append(segs[k][1])

    def time_of(tick):
        i = bisect_right(ticks, tick) - 1
        return seconds[i] + (tick - ticks[i]) * rates[i] / (ppqn * 1e6)

    return time_of


def _cap_tick(segs, ppqn, max_seconds):
    """First tick whose play time reaches max_seconds: one pass, no bisection."""
    scale = ppqn * 1e6
    sec = 0.0
    for k in range(1, len(segs)):
        t0, rate = segs[k - 1]
        span = (segs[k][0] - t0) * rate / scale
        if sec + span >= max_seconds:
            return t0 + int((max_seconds - sec) * scale / rate) + 1
        sec += span
    t0, rate = segs[-1]
    return t0 + int((max_seconds - sec) * scale / rate) + 1


def _skyline(candidates):
    """Keep non-overlapping notes; priority = longer, higher, earlier onset."""

    def priority(entry):
        s, e, pitch, key = entry
        return (round(e - s), pitch, -s, key)

    kept = []
    for entry in sorted(candidates, key=priority, reverse=True):
        s, e, pitch, _ = entry
        i = bisect_left(kept, (s,))
        if i > 0 and kept[i - 1][1] > s:
            continue
        overlap = False
        j = i
        while j < len(kept) and kept[j][0] < e:
            if kept[j][1] > s:
                overlap = True
                break
            j += 1
        if overlap:
            continue
        insort(kept, (s, e, pitch))
    return kept


def _emit(ppqn, tempos, tracks):
    def track_bytes(events, name=b""):
        # Track name goes in as a delta-0 FF 03 meta event, not raw bytes.
        out = bytearray(b"\x00\xff\x03" + bytes([len(name)]) + name) if name else bytearray()
        last = 0
        for tick, payload in sorted(events, key=lambda e: (e[0], e[1])):
            out += _write_varlen(tick - last) + payload
            last = tick
        out += b"\x00\xff\x2f\x00"
        return bytes(out)

    chunks = []
    tempo_events = [(0, b"\xff\x51\x03" + DEFAULT_TEMPO.to_bytes(3, "big"))]
    for (tick, tempo) in sorted(tempos, key=lambda t: t[0]):
        if tick != 0 or tempo != DEFAULT_TEMPO:
            tempo_events.append((tick, b"\xff\x51\x03" + tempo.to_bytes(3, "big")))
    chunks.append(track_bytes(tempo_events, b"TEMPO"))
    for voice, chan, program, notes in tracks:
        events = [(0, bytes([0xC0 | chan, program & 0x7F]))]
        for (s, e, pitch) in sorted(notes, key=lambda n: (n[0], n[2])):
            events.append((s, bytes([0x90 | chan, pitch, 64])))
            events.append((e, bytes([0x80 | chan, pitch, 0])))
        chunks.append(track_bytes(events, voice.encode("ascii")))
    body = b"".join(
        b"MTrk" + len(c).to_bytes(4, "big") + c for c in chunks
    )
    header = (b"MThd\x00\x00\x00\x06\x00\x01"
              + len(chunks).to_bytes(2, "big") + ppqn.to_bytes(2, "big"))
    return header + body


def reduce_smf(raw, *, max_seconds=600.0):
    """Reduce a general SMF byte string to a named four-voice SMF.

    Returns (reduced_bytes, stats); raises ReductionError when nothing maps.
    """
    if len(raw) > 32 * 1024 * 1024 or len(raw) < 14 or raw[:4] != b"MThd":
        raise ReductionError("not a bounded MIDI file")
    size = int.from_bytes(raw[4:8], "big")
    if size < 6 or len(raw) < 8 + size:
        raise ReductionError("invalid MIDI header")
    fmt = int.from_bytes(raw[8:10], "big")
    num_tracks = int.from_bytes(raw[10:12], "big")
    ppqn = int.from_bytes(raw[12:14], "big")
    if fmt not in (0, 1) or not 0 < num_tracks <= 128 or ppqn & 0x8000 or ppqn == 0:
        raise ReductionError("unsupported SMF format or time division")
    offset = 8 + size
    parsed = []
    for _ in range(num_tracks):
        if offset + 8 > len(raw) or raw[offset:offset + 4] != b"MTrk":
            raise ReductionError("missing MTrk chunk")
        n = int.from_bytes(raw[offset + 4:offset + 8], "big")
        offset += 8
        if n > 32 * 1024 * 1024 or offset + n > len(raw):
            raise ReductionError("invalid track length")
        parsed.append(_parse_track(raw[offset:offset + n]))
        offset += n
    tempos = [t for _, ts, _ in parsed for t in ts]
    segs = _tempo_segments(tempos)
    time_of = _time_of(segs, ppqn)
    total_end = max((n[3] for _, _, notes in parsed for n in notes), default=0)
    cap_tick = None
    if total_end and time_of(total_end) > max_seconds:
        cap_tick = _cap_tick(segs, ppqn, max_seconds)

    lines = {}
    drums = []
    for ti, (name, _, notes) in enumerate(parsed):
        name_drums = "".join(c for c in name.upper() if c.isalnum() or c == " ") in DRUM_ALIASES
        for (chan, pitch, s, e, prog) in notes:
            if not 1 <= pitch <= 127:
                continue
            if cap_tick is not None:
                if s >= cap_tick:
                    continue
                e = min(e, max(s + 1, cap_tick))
            entry = (s, e, pitch, (ti, chan, prog))
            if chan == 9 or name_drums:
                drums.append(entry)
            else:
                lines.setdefault((ti, chan), []).append(entry)

    ranked = sorted(
        lines.items(),
        key=lambda kv: (sorted(n[2] for n in kv[1])[len(kv[1]) // 2], kv[0]),
    )
    assign = {}
    if len(ranked) == 1:
        assign[ranked[0][0]] = "P1"
    elif len(ranked) >= 2:
        assign[ranked[-1][0]] = "P1"
        assign[ranked[0][0]] = "TR"
        if len(ranked) >= 3:
            assign[ranked[-2][0]] = "P2"
    by_voice = {"P1": [], "P2": [], "TR": [], "NO": drums}
    for key, notes in ranked:
        voice = assign.get(key)
        if voice:
            by_voice[voice].extend(notes)
    tracks = []
    kept_total = dropped = 0
    for voice, chan in VOICE_EMIT:
        kept = _skyline(by_voice[voice])
        dropped += len(by_voice[voice]) - len(kept)
        kept_total += len(kept)
        progs = [e[3][2] for e in by_voice[voice]]
        program = max(set(progs), key=progs.count) if progs else 0
        tracks.append((voice, chan, program, kept))
    if kept_total == 0:
        raise ReductionError("no reducible note content")
    duration = max((n[1] for t in tracks for n in t[3]), default=0)
    stats = {
        "notes": kept_total,
        "dropped_polyphony": dropped,
        "melodic_lines": len(ranked),
        "seconds": round(min(time_of(duration), max_seconds), 1),
        "voices": [t[0] for t in tracks if t[3]],
        "reducer": "gm-reduce-v2",
    }
    return _emit(ppqn, tempos, tracks), stats


def reduce_midi(raw, *, max_seconds=600.0):
    """decode_midi-compatible entry point: reduce, then decode unchanged."""
    reduced, stats = reduce_smf(raw, max_seconds=max_seconds)
    rows, load_stats = decode_midi(reduced, max_seconds=max_seconds)
    load_stats.update(stats)
    return rows, load_stats