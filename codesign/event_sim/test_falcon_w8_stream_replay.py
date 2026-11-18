import hashlib
import json
import zlib

import pytest

from . import falcon_w8_stream_replay as r


def trace():
    lines = []
    for w in range(32):
        for phase in range(4):
            for i in range(8):
                read = phase * 8 + i
                lba = r.LBA + read
                lines.append(r.Cmd(w, phase, read, lba, 1, 0, 512, 1))
    return lines


def rows(lines):
    return b"".join(c.row() for c in lines)


def test_bound_slices_are_complete_and_occurrence_disjoint(monkeypatch):
    monkeypatch.setattr(r, "entries", lambda _: None)
    bank = b"".join(bytes([j]) * 512 for j in range(32))
    raw = rows(trace())
    ref = dict(bank_sha256=hashlib.sha256(bank).hexdigest(), csv_sha256=hashlib.sha256(raw).hexdigest(),
               csv_schema="window,phase,read_ordinal,lba,sectors,skip_bytes,useful_bytes,direct")
    report = r.audit(bank, raw, ref)
    assert len(report["window_census"]) == 1
    assert report["window_census"][0]["windows"] == list(range(32))
    assert report["heldout_slice"]["command_rows_sha256"] == hashlib.sha256(rows(trace()[-32:])).hexdigest()
    assert report["heldout_slice"]["ordered_sector_crc32"] == f"{zlib.crc32(bank):08x}"
    assert report["calibration_holdout_lba_overlap_unique_sectors"] > 0
    assert all(a["window"] != report["heldout_slice"]["window"]
               for a in report["calibration_slices"])
    with pytest.raises(ValueError, match="unexpected ordered"):
        r.audit(bank, raw[:-1], ref)


def test_ambiguous_boundary_fails():
    lines = trace()
    first = lines[0]
    second = r.Cmd(0, 0, 0, first.lba, 1, 0, 512, 1)
    with pytest.raises(ValueError, match="non-contiguous useful"):
        r.classify_trace(rows([first, second, *lines[1:]]), 16384)


def test_repeat_crc_counts_sectors_twice_but_different_useful():
    bank = b"a" * 256 + b"b" * 256
    cmds = [r.Cmd(0, 0, 0, r.LBA, 1, 0, 256, 0), r.Cmd(0, 0, 1, r.LBA, 1, 256, 256, 0)]
    row = r.slice_record(bank, cmds, "repeat")
    assert row["locality"] == {"across_reads:repeat_last_sector": 1}
    assert row["ordered_sector_crc32"] == f"{zlib.crc32(bank * 2):08x}"
    assert row["ordered_useful_crc32"] == f"{zlib.crc32(bank):08x}"


def test_archived_receipt_distinguishes_adjacent_from_read_boundaries():
    rec = json.loads((r.HERE/"falcon_w8_stream_replay_receipt.json").read_text())
    hold = rec["heldout_slice"]
    assert hold["commands"] == 12851
    assert hold["short_commands"] == 275
    assert hold["locality"]["across_reads:repeat_last_sector"] == 246
    assert hold["locality"]["within_read:adjacent"] == 12600
    assert sum(hold["locality"].values()) == hold["commands"] - 1
