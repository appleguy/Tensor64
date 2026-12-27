"""Decode SummerCart64 image C's event recorder (rtl-e/n64/n64_profiler.sv).

The original bustest logs have TRC headers and TE event triples. Later probes
can include control=0x15 and MARK tag/lo/hi CPU Count brackets. Local times
refer to one recorder arm only. Use an explicit guest origin for a Perfetto
overlay. SD levels do not identify descriptor completion.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from statistics import median

CAPACITY = 2560
MASK = (1 << 32) - 1
NAMES = ("time", "PI latch", "PI gap", "PI end", "marker", "SD state")
LEGACY = re.compile(r"(4k_pwd[013]|8x64|128k)_vi[01]")


def fields(columns):
    result = {}
    for pair in columns:
        key, sep, value = pair.partition("=")
        if not sep or not key or not value or key in result:
            raise ValueError(f"bad or duplicate field {pair!r}")
        result[key] = value
    return result


def uint(value, bits):
    n = int(value, 16 if value.lower().startswith("0x") else 10)
    if not 0 <= n < 1 << bits:
        raise ValueError(f"outside unsigned {bits}-bit range: {value}")
    return n


def stamp_ns(count, origin):
    """Relative CP0 Count, bounded to half a wrap in either direction."""
    diff = ((count - origin + 2**31) & MASK) - 2**31
    return round(diff * 64 / 3)  # 46.875 MHz


@dataclass(frozen=True)
class Event:
    kind: int
    ticks: int
    value: int
    ns: int

    def args(self):
        values = {"raw": self.value, "delta": self.ticks}
        if self.kind == 1:
            values["addr_26_11"] = self.value
        elif self.kind == 2:
            # The /RD gap is a separate 12-bit counter in the 100 MHz domain.
            values.update(gap_ns=self.value * 10, saturated=self.value == 4095)
        elif self.kind == 3:
            values["strobe_count_16_1"] = self.value
        elif self.kind == 5:
            values.update({key: bool(self.value & (1 << bit)) for bit, key in enumerate(
                ("writing_memory", "data_busy", "clock_stopped", "error"))})
        return values


@dataclass
class Capture:
    case: str
    control: int
    declared: int
    lost: bool
    full: bool
    events: list[Event] = field(default_factory=list)
    marks: dict[int, tuple[int, int]] = field(default_factory=dict)

    @property
    def tick_ns(self):
        return 320 if self.control & 2 else 10

    @property
    def problems(self):
        return [why for bad, why in (
            (not self.declared, "empty"),
            (len(self.events) != self.declared, "truncated"),
            (self.lost, "PI event lost"), (self.full or self.declared == CAPACITY, "full"),
        ) if bad]

    def append(self, triple):
        if len(self.events) >= self.declared:
            raise ValueError(f"{self.case}: more triples than declared")
        t, dt, payload = triple.split(":")
        kind, ticks = uint(t, 3), uint(dt, 13)
        if kind >= len(NAMES):
            raise ValueError(f"{self.case}: reserved event type {kind}")
        value = uint(payload, (0, 16, 12, 16, 16, 4)[kind])
        flag = (0, 16, 4, 16, 0, 8)[kind]
        if flag and not self.control & flag:
            raise ValueError(f"{self.case}: {NAMES[kind]} disabled")
        last = self.events[-1].ns if self.events else 0
        self.events.append(Event(kind, ticks, value, last + ticks * self.tick_ns))

    def alignment(self, origin):
        """Intersect marker brackets without fitting a different FPGA rate.

        Report conflicting observations. Never silently shift one marker or
        infer an absolute clock from an unmarked log.
        """
        if not self.marks:
            raise ValueError(f"{self.case}: no guest clock brackets")
        offsets = []
        for tag, (lo, hi) in self.marks.items():
            hits = [e.ns for e in self.events if e.kind == 4 and e.value == tag]
            if len(hits) != 1 or (hi - lo) & MASK >= 2**31:
                raise ValueError(f"{self.case}: ambiguous marker {tag:#x}")
            # Count is quantized. Include the last whole observed Count bin.
            left = stamp_ns(lo, origin) - hits[0]
            right = stamp_ns((hi + 1) & MASK, origin) - hits[0]
            offsets.append((left, right))
        a, b = max(lo for lo, _ in offsets), min(hi for _, hi in offsets)
        if a > b:
            raise ValueError(f"{self.case}: disjoint marker brackets by {a-b} ns")
        return a, b

    def records(self, origin=None):
        """Instant events for perfetto_n64. Never export a partial price."""
        if self.problems:
            raise ValueError(f"{self.case}: {', '.join(self.problems)}")
        if origin is None:
            extra, offset = {"clock": "local"}, 0
        else:
            a, b = self.alignment(origin)
            extra = dict(clock="guest", origin_count=origin, offset_lo_ns=a, offset_hi_ns=b)
            offset = (a + b) // 2
            if self.events[0].ns + offset < 0:
                raise ValueError("choose a Count origin before the first event")
        return [dict(unit="sd" if e.kind == 5 else "pi", name=NAMES[e.kind],
                     ts_ns=e.ns + offset, dur_ns=0,
                     args=dict(case=self.case, tick_ns=self.tick_ns, **extra, **e.args()))
                for e in self.events]

    def summary(self):
        report = dict(case=self.case, control=hex(self.control), tick_ns=self.tick_ns,
                      declared=self.declared, printed=len(self.events), lost=self.lost,
                      full=self.full, problems=self.problems,
                      kinds=dict(Counter(NAMES[e.kind] for e in self.events)))
        if not self.problems:
            report["last_event_ns"] = self.events[-1].ns
            if LEGACY.fullmatch(self.case):
                report["bursts"] = self.bustest_windows()
            if self.marks:
                origin = next(iter(self.marks.values()))[0]
                report["origin_count"] = origin
                try:
                    report["offset_ns"] = self.alignment(origin)
                except ValueError as exc:
                    report["alignment_error"] = str(exc)
        return report

    def bustest_windows(self):
        """Only bustest's known aligned reads at DATA=0x10200000.

        Address fragments alone do not specify size, direction or even the
        complete address. Exclude the register transactions bracketing DATA.
        """
        windows = []
        start = None
        for e in self.events:
            if e.kind == 1:
                start = e if 1024 <= e.value <= 1038 else None
                gaps = []
            elif start and e.kind == 2:
                gaps.append(e)
            elif start and e.kind == 3:
                row = dict(addr_26_11=start.value, latch_to_end_ns=e.ns - start.ns,
                           strobe_count_16_1=e.value, gaps=len(gaps))
                if gaps:
                    row["latch_to_first_rd_ns"] = gaps[0].value * 10
                # One startup gap, then 31 intervals for an aligned 4 KiB
                # transfer. Additional pauses must not be called 128 B groups.
                if self.case.startswith("4k_") and e.value == 1024 and len(gaps) == 32:
                    row["median_128B_ns"] = median(b.ns-a.ns for a, b in zip(gaps, gaps[1:]))
                    row["median_pause_ns"] = median(g.value * 10 for g in gaps[1:])
                windows.append(row)
                start = None
        return windows



def parse(lines):
    """Decode a session, retaining incomplete windows for diagnosis."""
    captures, brackets = {}, {}
    current = None
    for number, line in enumerate(lines, 1):
        line = line.strip("\0\r\n ")
        try:
            if line.startswith("TRC,"):
                _, case, *parts = line.split(",")
                meta = fields(parts)
                if not case or case in captures:
                    raise ValueError(f"empty or repeated case {case}")
                if "control" in meta:
                    control = uint(meta["control"], 6)
                elif LEGACY.fullmatch(case):
                    control = 0x35 if case.startswith("128k_") else 0x15
                else:
                    raise ValueError("specify recorder control for this capture")
                count = uint(meta["events"], 13)
                if count > CAPACITY or not control & 1:
                    raise ValueError("recorder capacity or control")
                current = captures[case] = Capture(case, control, count,
                                                   bool(uint(meta["lost"], 1)),
                                                   bool(uint(meta["full"], 1)))
            elif line.startswith("TE "):
                if current is None:
                    raise ValueError("orphan TE record")
                for triple in line.split()[1:]:
                    current.append(triple)
            elif line.startswith("MARK,"):
                _, case, *parts = line.split(",")
                meta = fields(parts)
                tag = uint(meta["tag"], 16)
                events = brackets.setdefault(case, {})
                if not tag or tag in events:
                    raise ValueError("marker tags must be unique and nonzero")
                events[tag] = uint(meta["lo"], 32), uint(meta["hi"], 32)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"line {number}: {exc}") from exc
    for case, capture in captures.items():
        capture.marks = brackets.get(case, {})
    if not captures:
        raise ValueError("missing TRC header")
    return captures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--case", help="select exactly one TRC window")
    parser.add_argument("--fpga-out", type=Path, help="event list for perfetto_n64 --fpga-profiler")
    clocks = parser.add_mutually_exclusive_group()
    clocks.add_argument("--origin-count", type=lambda s: uint(s, 32),
                        help="guest Count origin shared with the companion trace")
    clocks.add_argument("--relative", action="store_true", help="local window only, no CPU overlay")
    args = parser.parse_args(argv)
    try:
        with args.log.open(encoding="utf-8") as src:
            traces = parse(src)
        if args.case:
            traces = {args.case: traces[args.case]}
        if args.fpga_out:
            if not args.case or (args.origin_count is None and not args.relative):
                parser.error("export requires --case and either --origin-count or --relative")
            events = traces[args.case].records(args.origin_count)
            if args.fpga_out.resolve() == args.log.resolve():
                parser.error("choose an output distinct from the capture")
            args.fpga_out.write_text(json.dumps(events, indent=2) + "\n")
        print(json.dumps([c.summary() for c in traces.values()], indent=2))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
