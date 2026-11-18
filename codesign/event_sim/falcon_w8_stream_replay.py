"""Freeze exact-order Falcon W8 transport calibration slices and a final-window holdout."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import zlib

from .falcon_w8_source_tick import LBA, SECTOR, entries

HERE = Path(__file__).parent
CAL, HOLDOUT = 1, 31


@dataclass(frozen=True)
class Cmd:
    window: int
    phase: int
    read: int
    lba: int
    sectors: int
    skip: int
    useful: int
    direct: int

    def row(self):
        return (",".join(str(v) for v in vars(self).values()) + "\n").encode()


def classify_trace(trace, bank_bytes):
    windows = [[] for _ in range(32)]
    prev = None
    for line in trace.splitlines():
        c = Cmd(*map(int, line.split(b",")))
        if (not 0 <= c.window < len(windows) or c.phase not in range(4)
                or c.read < 0 or not 1 <= c.sectors <= 16 or c.lba < LBA
                or (c.lba - LBA + c.sectors) * SECTOR > bank_bytes
                or not 0 <= c.skip < SECTOR or not 0 < c.useful <= c.sectors*SECTOR-c.skip
                or c.direct not in (0, 1) or c.direct and (c.skip or c.useful != c.sectors*SECTOR)):
            raise ValueError("invalid command geometry")
        if prev is None or prev.window != c.window:
            if c.window != (prev.window + 1 if prev else 0) or c.read != 0 or c.phase != 0:
                raise ValueError("invalid window boundary")
        elif c.phase < prev.phase or not 0 <= c.read-prev.read <= 1:
            raise ValueError("invalid logical read order")
        elif c.read == prev.read and (
                c.phase != prev.phase or c.lba*SECTOR+c.skip != prev.lba*SECTOR+prev.skip+prev.useful):
            raise ValueError("non-contiguous useful bytes inside a logical read")
        windows[c.window].append(c)
        prev = c
    if any(not seq for seq in windows):
        raise ValueError("missing decode windows")
    return windows


def locality(seq):
    counts = Counter()
    for a, b in zip(seq, seq[1:]):
        d = b.lba - (a.lba + a.sectors)
        pattern = ("adjacent" if not d else "repeat_last_sector" if d == -1 else
                   "forward_gap" if d > 0 else "rewind_or_deeper_overlap")
        boundary = "within_read" if a.read == b.read else "across_reads"
        counts[f"{boundary}:{pattern}"] += 1
    return dict(commands=len(seq), request_bytes=sum(c.sectors for c in seq) * SECTOR,
                useful_bytes=sum(c.useful for c in seq), locality=dict(counts),
                short_commands=sum(c.sectors < 16 for c in seq))


def slice_record(bank, seq, name):
    raw_crc, useful_crc, digest = 0, 0, hashlib.sha256()
    for c in seq:
        off = (c.lba-LBA)*SECTOR
        raw = memoryview(bank)[off: off+c.sectors*SECTOR]
        raw_crc = zlib.crc32(raw, raw_crc)
        useful_crc = zlib.crc32(raw[c.skip: c.skip+c.useful], useful_crc)
        digest.update(c.row())
    return dict(name=name, window=seq[0].window, read_first=seq[0].read, read_last=seq[-1].read,
                phase_first=seq[0].phase, phase_last=seq[-1].phase,
                command_rows_sha256=digest.hexdigest(), ordered_sector_crc32=f"{raw_crc:08x}",
                ordered_useful_crc32=f"{useful_crc:08x}", **locality(seq))


def audit(bank, trace, reference):
    entries(bank)
    digest = hashlib.sha256(trace).hexdigest()
    if digest != reference["csv_sha256"] or reference["csv_schema"] != (
            "window,phase,read_ordinal,lba,sectors,skip_bytes,useful_bytes,direct"):
        raise ValueError("unexpected ordered command trace")
    windows = classify_trace(trace, len(bank))
    c = windows[CAL]
    # Include both sides of real logical read transitions, not partial slabs.
    start_forward, start_head, start_display = (next(x.read for x in c if x.phase == phase)
                                                for phase in (1, 2, 3))
    center_forward = (start_head + start_forward) // 2
    bounds = [("embedding_to_body", start_forward - 1, start_forward + 1),
              ("steady_body", center_forward - 1, center_forward + 1),
              ("body_to_head", start_head - 1, start_head + 1),
              ("head_to_display", start_display - 1, c[-1].read)]
    if not (bounds[0][1] >= 0 and all(a[2] < b[1] for a, b in zip(bounds, bounds[1:]))):
        raise ValueError("calibration slices overlap or start outside window")
    cal = [slice_record(bank, [x for x in c if lo <= x.read <= hi], name)
           for name, lo, hi in bounds]
    h = windows[HOLDOUT]
    cal_lbas = {lba for x in c if any(r["read_first"] <= x.read <= r["read_last"] for r in cal)
                for lba in range(x.lba, x.lba+x.sectors)}
    hold_lbas = {lba for x in h for lba in range(x.lba, x.lba+x.sectors)}
    census = {}
    for i, seq in enumerate(windows):
        row = locality(seq)
        key = json.dumps(row, sort_keys=True)
        census.setdefault(key, dict(**row, windows=[]))["windows"].append(i)
    return dict(scope="nominal SD command geometry only; no card timing or authorization",
                bank_sha256=reference["bank_sha256"], trace_sha256=digest,
                window_census=list(census.values()),
                calibration_slices=cal, heldout_slice=slice_record(bank, h, "last_decode_window"),
                calibration_holdout_lba_overlap_unique_sectors=len(cal_lbas & hold_lbas),
                cohort_note="Disjoint command occurrences, not disjoint weights/LBAs. Ordered read-only "
                "replay omits compute/display gaps, cache history and retries; reserve actual "
                "whole-token validation on a separate known-good run.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank", type=Path)
    cli.add_argument("trace", type=Path)
    args = cli.parse_args()
    ref = json.loads((HERE/"falcon_w8_command_tick_receipt.json").read_text())
    print(json.dumps(audit(args.bank.read_bytes(), args.trace.read_bytes(), ref),
                     sort_keys=True, indent=2))
