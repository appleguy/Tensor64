"""Small tests for gm_reduce: synthetic general-MIDI -> four NES-MDB voices."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from neural_composer.gm_reduce import ReductionError, reduce_midi, reduce_smf


def _vlq(n):
    out = bytearray([n & 0x7F])
    n >>= 7
    while n:
        out.insert(0, (n & 0x7F) | 0x80)
        n >>= 7
    return bytes(out)


def _track(events, name=None):
    body = b""
    if name is not None:
        body += bytes([0xFF, 0x03, len(name)]) + name.encode()
    last = 0
    for tick, payload in events:
        body += _vlq(tick - last) + payload
        last = tick
    body += b"\x00\xff\x2f\x00"
    return b"MTrk" + len(body).to_bytes(4, "big") + body


def _file(tracks, ppqn=240):
    body = b"".join(tracks)
    return (b"MThd\x00\x00\x00\x06\x00\x01"
            + len(tracks).to_bytes(2, "big") + ppqn.to_bytes(2, "big") + body)


def _on(ch, pitch):
    return bytes([0x90 | ch, pitch, 0x7F])


def _off(ch, pitch):
    return bytes([0x80 | ch, pitch, 0x00])


def _synth():
    tempo = _track([(0, bytes.fromhex("ff510307a120"))], "Tempo")
    lead = _track([(0, _on(0, 72)), (240, _off(0, 72)),
                   (120, _on(0, 74)), (360, _off(0, 74)),
                   (600, _on(0, 71)), (840, _off(0, 71))], "Lead")
    strings = _track([(0, _on(1, 60)), (240, _off(1, 60)),
                      (300, _on(1, 67)), (540, _off(1, 67))], "Strings")
    tuba = _track([(0, _on(2, 36)), (120, _off(2, 36)),
                   (200, _on(2, 43)), (440, _off(2, 43))], "Tuba")
    drums = _track([(0, _on(9, 37)), (60, _off(9, 37)),
                    (240, _on(9, 42)), (300, _off(9, 42))], "Drums")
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
    assert abs(stats["seconds"] - 1.75) < 0.01


def test_drum_only_and_rejects():
    drums = _track([(0, _on(9, 36)), (60, _off(9, 36))])
    rows, stats = reduce_midi(_file([drums]))
    assert stats["voices"] == ["NO"] and rows[0][3] == 36
    for bad in (b"RIFF\x00\x00\x00\x00junkjunkjunk", b"MThd\x00\x00\x00\x06\x00\x02\x00\x01\x00\xf0"):
        try:
            reduce_smf(bad)
            raise AssertionError("expected ReductionError")
        except ReductionError:
            pass


if __name__ == "__main__":
    test_reduce_maps_four_voices()
    test_drum_only_and_rejects()
    print("gm_reduce tests OK")