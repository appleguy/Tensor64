#!/usr/bin/env python3
"""Decode a T64 launch-to-HALT capture without changing its raw bytes."""
import hashlib
import json
from pathlib import Path
import re

MODES = (0, 128, 512, 2048)
LINE = re.compile(
    r"^T64TICK,SAMPLE,mode=(\d+),control_ops=(\d+),start=(\d+),end=(\d+),"
    r"elapsed=(\d+),status=([0-9a-fA-F]{8}),timeout=(\d+)$"
)


def parse(capture: Path, rom: Path):
    raw = capture.read_bytes()
    text = raw.decode("ascii")
    rom_hash = hashlib.sha256(rom.read_bytes()).hexdigest()
    lines = text.splitlines()
    attestations = [line.split("=", 1)[1] for line in lines if line.startswith("ROM_SHA256=")]
    if attestations != [rom_hash]:
        raise ValueError("capture must contain exactly one matching ROM_SHA256 attestation")
    starts = [line for line in lines if line.startswith("T64TICK,START,")]
    if len(starts) != 1 or "fixture=T64-TICK-HOLDOUT-LAUNCH-HALT-V1" not in starts[0]:
        raise ValueError("missing/duplicate START or wrong fixture identity")
    if lines.count("T64TICK,DONE,records=4") != 1:
        raise ValueError("missing/duplicate DONE marker")
    rows = []
    for line in lines:
        if not line.startswith("T64TICK,SAMPLE,"):
            continue
        match = LINE.fullmatch(line)
        if not match:
            raise ValueError(f"malformed sample row: {line}")
        mode, ops, start, end, elapsed, status, timeout = match.groups()
        mode, ops, start, end, elapsed, status, timeout = (
            int(mode), int(ops), int(start), int(end), int(elapsed), int(status, 16), int(timeout)
        )
        wrapped_delta = (end - start) & 0xFFFFFFFF
        if mode != len(rows) or mode >= len(MODES) or ops != MODES[mode]:
            raise ValueError("samples must appear once in fixed mode order")
        if elapsed != wrapped_delta or elapsed == 0:
            raise ValueError("elapsed field does not match raw 32-bit Count wrap arithmetic")
        if timeout or not (status & 1) or not (status & 2):
            raise ValueError("sample timed out or RSP did not HALT+BREAK")
        rows.append({"mode": mode, "control_ops": ops, "start_count_u32": start,
                     "end_count_u32": end, "elapsed_count_ticks_u32": elapsed,
                     "final_status_u32": status, "timeout": timeout})
    if len(rows) != 4:
        raise ValueError(f"expected exactly four samples; got {len(rows)}")
    return {"evidence": "UNSCORED CAPTURE INPUT; evidence class must be supplied by the run owner",
            "fixture": "T64-TICK-HOLDOUT-LAUNCH-HALT-V1", "rom_sha256": rom_hash,
            "capture_sha256": hashlib.sha256(raw).hexdigest(),
            "count_wrap": "elapsed=(end_count_u32-start_count_u32) modulo 2^32",
            "samples": rows}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("rom", type=Path)
    args = parser.parse_args()
    print(json.dumps(parse(args.capture, args.rom), indent=2, sort_keys=True))
