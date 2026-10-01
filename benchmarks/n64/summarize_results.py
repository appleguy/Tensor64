#!/usr/bin/env python3
"""Summarize T64BENCH records from a libdragon emulator log."""

from __future__ import annotations

import argparse
import hashlib
import statistics
from collections import defaultdict
from pathlib import Path


def parse(path: Path) -> tuple[list[str], dict[str, list[list[str]]]]:
    raw_lines = path.read_text(errors="replace").splitlines()
    records: dict[str, list[list[str]]] = defaultdict(list)
    for line in raw_lines:
        if not line.startswith("T64BENCH,"):
            continue
        fields = line.split(",")
        if len(fields) >= 2:
            records[fields[1]].append(fields[2:])
    return raw_lines, records


def median_int(values: list[int]) -> int:
    return int(statistics.median(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    raw_lines, records = parse(args.log)
    raw_bytes = args.log.read_bytes()
    start = records.get("START", [[]])[0]
    start_fields = ",".join(start)
    done = bool(records.get("DONE"))
    print("# Ares native macOS/arm64 benchmark summary")
    print()
    print(f"- Raw log: `{args.log}`")
    print(f"- SHA-256: `{hashlib.sha256(raw_bytes).hexdigest()}`")
    print(f"- Start record: `{start_fields}`")
    print(f"- Complete marker: {'present' if done else '**missing**'}")
    print()

    print("## CPU INT8 dot")
    print()
    print("Each sample performs exactly 65,536 distinct signed INT8 MACs; smaller N values use disjoint data slices.")
    print()
    print("| N | Repeats | Samples | Median guest ticks | Guest-counter ms | MAC/s |")
    print("|---:|---:|---:|---:|---:|---:|")
    for n_text, repeat_text in sorted(
        {(row[0], row[1]) for row in records.get("CPU_I8_DOT", [])},
        key=lambda pair: int(pair[0]),
    ):
        rows = [row for row in records["CPU_I8_DOT"] if row[0] == n_text and row[1] == repeat_text]
        ticks = median_int([int(row[3]) for row in rows])
        macs = int(n_text) * int(repeat_text)
        macc_per_sec = macs * 46_875_000 / ticks
        print(f"| {n_text} | {repeat_text} | {len(rows)} | {ticks:,} | {ticks / 46_875:.3f} | {macc_per_sec:,.0f} |")
    print()

    print("## RSP transform proxy")
    print()
    print("The timed RSP interval covers compute after inputs are loaded; CPU timing covers its FP32 transform loop.")
    print()
    print("| Workload | MACs/sample | Samples | Median guest ticks | Guest-counter ms |")
    print("|---|---:|---:|---:|---:|")
    for name, mac_index, tick_index in (("CPU_F32_MATVEC", 2, 4), ("RSP_Q16_MATVEC", 2, 4)):
        rows = records.get(name, [])
        if rows:
            ticks = median_int([int(row[tick_index]) for row in rows])
            print(f"| {name} | {int(rows[0][mac_index]):,} | {len(rows)} | {ticks:,} | {ticks / 46_875:.3f} |")
    correctness = records.get("CORRECTNESS", [])
    sanity = records.get("RSP_MATVEC_SANITY", [])
    if correctness or sanity:
        print()
        print(f"Transform correctness records: `{correctness}`; sanity: `{sanity}`.")
    print()

    print("## RSPQ DMA to/from DMEM")
    print()
    print("These intervals include RSPQ dispatch and `rspq_wait()` synchronization; they are not isolated raw DMA latency.")
    print()
    print("| Direction | Bytes | Samples | Median guest ticks | Guest-counter ms |")
    print("|---|---:|---:|---:|---:|")
    for name in ("RSP_DMA_TO_DMEM", "RSP_DMA_TO_RDRAM"):
        for byte_text in sorted({row[0] for row in records.get(name, [])}, key=int):
            rows = [row for row in records[name] if row[0] == byte_text]
            ticks = median_int([int(row[2]) for row in rows])
            print(f"| {name} | {byte_text} | {len(rows)} | {ticks:,} | {ticks / 46_875:.3f} |")
    print()

    print("## PI ROM-to-RDRAM reads")
    print()
    print("| Bytes | Samples | Median guest ticks | Guest-counter ms | MB/s decimal | MiB/s |")
    print("|---:|---:|---:|---:|---:|---:|")
    for byte_text in sorted({row[0] for row in records.get("PI_DMA", []) if row[0].isdigit()}, key=int):
        rows = [row for row in records["PI_DMA"] if row[0] == byte_text]
        ticks = median_int([int(row[3]) for row in rows])
        byte_count = int(byte_text)
        mbps = byte_count * 46_875_000 / ticks / 1_000_000
        mibps = mbps * 1_000_000 / (1024 * 1024)
        print(f"| {byte_count:,} | {len(rows)} | {ticks:,} | {ticks / 46_875:.3f} | {mbps:.3f} | {mibps:.3f} |")
    print()
    print("**Interpretation:** guest counters in Ares v148 on native macOS/arm64; not physical N64 timing. PI and RSPQ results do not include concurrent CPU/RSP/PI contention. No tokens/s prediction follows from these primitive measurements.")


if __name__ == "__main__":
    main()
