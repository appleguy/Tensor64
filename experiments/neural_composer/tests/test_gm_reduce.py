"""Small, fast tests for gm_reduce: synthetic general-MIDI -> four NES-MDB voices."""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from neural_composer.gm_reduce import ReductionError, reduce_midi, reduce_smf


def _vlq(n):
    assert n >= 0
    out = bytearray([n & 0x7F])
    n >>= 7
    while n:
        out.insert(0, (n & 0x7F) | 0x80)
        n >>= 7
    return bytes(out)


def _track(events, name=None):
    body = b""
    if name is not None:
        body += b"\x00" + bytes([0xFF, 0x03, len(name)]) + name.encode()
    last = 0
    for tick, payload in sorted(events):
        body += _vlq(tick - last) + payload
        last = tick
    body += b"\x00\xff\x2f\x00"
    return b"MTrk" + len(body).to_bytes(4, "big") + body


def _file(tracks, ppqn=240, fmt=1):
    body = b"".join(tracks)
    return (b"MThd\x00\x00\x00\x06" + fmt.to_bytes(2, "big")
            + len(tracks).to_bytes(2, "big") + ppqn.to_bytes(2, "big") + body)


def _on(ch, pitch):
    return bytes([0x90 | ch, pitch, 0x7F])


def _off(ch, pitch):
    return bytes([0x80 | ch, pitch, 0x00])


def _notes(specs):
    """specs: iterable of (channel, pitch, start_tick, length_ticks)."""
    events = []
    for chan, pitch, start, length in specs:
        events.append((start, _on(chan, pitch)))
        events.append((start + length, _off(chan, pitch)))
    return events


def _synth():
    tempo = _track([(0, bytes.fromhex("ff510307a120"))], "Tempo")
    lead = _track(_notes([(0, 72, 0, 240), (0, 74, 120, 240), (0, 71, 600, 240)]), "Lead")
    strings = _track(_notes([(1, 60, 0, 240), (1, 67, 300, 240)]), "Strings")
    tuba = _track(_notes([(2, 36, 0, 120), (2, 43, 200, 240)]), "Tuba")
    drums = _track(_notes([(9, 37, 0, 60), (9, 42, 240, 60)]), "Drums")
    return _file([tempo, lead, strings, tuba, drums])


def test_reduce_maps_four_voices():
    rows, stats = reduce_midi(_synth())
    assert rows and all(len(r) == 4 for r in rows)
    col = lambda i: {r[i] for r in rows}
    assert 74 in col(0) and 71 in col(0) and 72 not in col(0)
    assert 60 in col(1) and 67 in col(1)
    assert 36 in col(2) and 43 in col(2)
    assert 37 in col(3) and 42 in col(3)
    assert stats["overlap_frames"] == 0
    assert stats["dropped_polyphony"] == 1
    assert stats["melodic_lines"] == 3
    assert abs(stats["seconds"] - 1.75) < 0.06


def test_drum_only_and_rejects():
    drums = _track(_notes([(9, 36, 0, 60)]))
    rows, stats = reduce_midi(_file([drums]))
    assert stats["voices"] == ["NO"] and rows[0][3] == 36
    for bad in (b"RIFF\x00\x00\x00\x00junkjunkjunk",
                b"MThd\x00\x00\x00\x06\x00\x02\x00\x01\x00\xf0"):
        try:
            reduce_smf(bad)
            raise AssertionError("expected ReductionError")
        except ReductionError:
            pass


def test_600s_cap_single_pass():
    specs = []
    tick = 0
    for i in range(290_000 // 96):
        specs.append((2, 40 + i % 20, tick, 112))
        specs.append((3, 45 + i % 12, tick + 48, 112))
        tick += 96
    song = _track(_notes(specs), "Bass")
    t0 = time.perf_counter()
    rows, stats = reduce_midi(_file([song]))
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"too slow: {elapsed:.1f}s"
    assert stats["seconds"] == 600.0
    assert stats["dropped_polyphony"] > 0
    assert len(rows) <= 600 * 24 + 1


if __name__ == "__main__":
    test_reduce_maps_four_voices()
    test_drum_only_and_rejects()
    test_600s_cap_single_pass()
    print("gm_reduce tests OK")