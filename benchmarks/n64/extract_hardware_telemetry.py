#!/usr/bin/env python3
"""Validate a 32 KiB T64HW02 SRAM image and extract its CSV-like payload."""

import argparse
import pathlib
import struct
import sys
import zlib


HEADER_SIZE = 32
IMAGE_SIZE = 32768
MAGIC = b"T64HW02\0"
DONE = 0x444F4E45
RUN = 0x52554E21
PART = 0x50415254

RECORD_TAGS = {
    "T64BENCH", "T64HW", "META", "NOTE", "CPU_FIELDS", "MEM_FIELDS",
    "PI_ALIGN_FIELDS", "CPU", "MEM", "CACHE", "PI_ALIGN", "PI_OVERLAP",
    "PI_FIELDS", "PI_DECODE_FIELDS", "PI_CONFIG", "PI_BLOCK", "PI_DECODE_SLABS", "MODEL_PI",
    "STATUS",
}


def parse_payload(payload: bytes, marker: int):
    if not payload:
        raise ValueError("empty telemetry payload")
    try:
        text = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"payload is not valid UTF-8: {exc}") from exc
    if "\0" in text:
        raise ValueError("payload contains an embedded NUL byte")
    if not text.endswith("\n"):
        raise ValueError("payload does not end at a complete newline-delimited record")

    rows = text.splitlines()
    record_count = 0
    statuses = set()
    schema = None
    block_cases = 0
    slab_replays = 0
    for line_number, row in enumerate(rows, start=1):
        if not row:
            raise ValueError(f"blank record at line {line_number}")
        fields = row.split(",")
        tag = fields[0]
        if tag not in RECORD_TAGS:
            raise ValueError(f"unknown record tag {tag!r} at line {line_number}")
        record_count += 1
        if tag == "T64HW" and len(fields) >= 2 and fields[1] == "TRUNCATED":
            raise ValueError("payload contains a T64HW,TRUNCATED row")
        if tag == "META":
            for field in fields[1:]:
                if field.startswith("schema="):
                    try:
                        candidate = int(field.partition("=")[2])
                    except ValueError as exc:
                        raise ValueError(f"invalid META schema at line {line_number}") from exc
                    if candidate not in (2, 3):
                        raise ValueError(f"unsupported telemetry schema {candidate}")
                    if schema is not None and schema != candidate:
                        raise ValueError("payload contains conflicting META schemas")
                    schema = candidate
        elif tag == "STATUS" and len(fields) >= 3:
            statuses.add((fields[1], fields[2]))
        elif tag == "PI_BLOCK" and len(fields) >= 3 and fields[1] != "ERROR":
            block_cases += 1
        elif tag == "PI_DECODE_SLABS" and len(fields) >= 3 and fields[1] != "ERROR":
            slab_replays += 1

    if not record_count:
        raise ValueError("payload has no telemetry records")
    if marker == DONE:
        if schema is None:
            raise ValueError("complete payload has no supported META schema")
        if schema == 2:
            required = {
                ("overall", "passed"), ("memory_suite", "passed"),
                ("pi_overlap_suite", "passed"), ("pi_alignment_suite", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-2 capture lacks passing statuses: {missing}")
        elif schema == 3:
            required = {
                ("capture", "passed"), ("actual_decode", "passed"),
                ("model_pi_suite", "passed"), ("model_pi_overall", "passed"),
            }
            missing = sorted(required - statuses)
            if missing:
                raise ValueError(f"complete schema-3 capture lacks passing statuses: {missing}")
            if block_cases != 60 or slab_replays != 4:
                raise ValueError(
                    "complete schema-3 capture requires 60 PI_BLOCK cases and 4 "
                    f"PI_DECODE_SLABS replays; found {block_cases} and {slab_replays}"
                )
            bench_events = {
                (fields[1], fields[2]) for fields in
                (row.split(",") for row in rows)
                if len(fields) >= 3 and fields[0] == "T64BENCH"
            }
            if ("MODEL_PI_DONE", "1") not in bench_events:
                raise ValueError("complete schema-3 capture lacks T64BENCH,MODEL_PI_DONE,1")
            if ("SMOL_RUN_DONE", "1") not in bench_events:
                raise ValueError("complete schema-3 capture lacks T64BENCH,SMOL_RUN_DONE,1")
    return text, schema or 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sram_image", type=pathlib.Path)
    parser.add_argument("-o", "--output", type=pathlib.Path,
                        help="write extracted telemetry text here (default: stdout)")
    parser.add_argument("--allow-partial", action="store_true",
                        help="also accept a CRC-valid PART or RUN! checkpoint without a DONE marker")
    args = parser.parse_args()

    image = args.sram_image.read_bytes()
    if len(image) != IMAGE_SIZE:
        parser.error(f"SRAM image must be exactly {IMAGE_SIZE} bytes; got {len(image)}")
    if image[:8] != MAGIC:
        parser.error("missing T64HW02 magic; use the raw SRAM dump without byte swapping")
    length, expected_crc, marker, sequence, ticks_per_sec, reserved = struct.unpack(
        ">6I", image[8:32])
    if marker != DONE and not (args.allow_partial and marker in (RUN, PART)):
        parser.error(f"capture is incomplete (state marker 0x{marker:08x}, sequence {sequence})")
    if length > len(image) - HEADER_SIZE:
        parser.error(f"payload length {length} exceeds available SRAM bytes")
    payload = image[HEADER_SIZE:HEADER_SIZE + length]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        parser.error(f"payload CRC mismatch: expected {expected_crc:08x}, got {actual_crc:08x}")
    if ticks_per_sec == 0:
        parser.error("invalid zero tick rate")

    try:
        _, schema = parse_payload(payload, marker)
    except ValueError as exc:
        parser.error(str(exc))

    if args.output:
        args.output.write_bytes(payload)
    else:
        sys.stdout.buffer.write(payload)
    state = "complete" if marker == DONE else (
        "partial checkpoint (PART)" if marker == PART else "partial checkpoint (RUN!)"
    )
    print(f"validated T64HW02 {state}: bytes={length} crc32={actual_crc:08x} "
          f"sequence={sequence} ticks_per_sec={ticks_per_sec} schema={schema or 'not-yet-recorded'} "
          f"reserved={reserved}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
