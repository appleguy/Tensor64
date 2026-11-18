#!/usr/bin/env python3
"""Offline 32-token acceptance checker; does not launch Ares or access the console."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

TOKEN_PREFIX = "T64BENCH,FALCON_TOKEN,"
TOKEN = re.compile(TOKEN_PREFIX + r"n=([0-9]+),id=([0-9]+),logits_crc=([0-9a-fA-F]{8})")
EMIT_PREFIX = "T64BENCH,SMOL_TOKEN,"
EMIT = re.compile(EMIT_PREFIX + r"n=([0-9]+),id=([0-9]+),pos=([0-9]+),"
                  r"logit_milli=-?[0-9]+,hex=(?:[0-9a-f]{2}){0,48}")
TEXT_DONE = "T64BENCH,SMOL_TEXT_DONE,"
ORACLE = re.compile(r"([0-9]+) ([0-9]+) ([0-9a-fA-F]{8})")
INIT_PREFIX = "T64BENCH,SMOL_INIT,"
INIT = re.compile(INIT_PREFIX + r"ctx=([0-9]+),max_prompt=([0-9]+),heap_used=[0-9]+,rdram=8388608")
PROMPT_PREFIX = "T64BENCH,SMOL_PROMPT,"
PROMPT = re.compile(PROMPT_PREFIX + r"index=([0-9]+),tokens=([0-9]+),label=(.+)")
SLAB_PREFIX = "T64BENCH,W8_HEAP_SLAB,"
SLAB = re.compile(SLAB_PREFIX + r"start=0x([0-9a-fA-F]{8}),end=0x([0-9a-fA-F]{8}),"
                  r"heap_top=0x([0-9a-fA-F]{8}),stack_floor=0x([0-9a-fA-F]{8})")
W8_SLAB_BYTES = 0xEE800
STACK_FLOOR = 0x807F0000
TESTFS_PREFIX = "T64BENCH,FALCON_SD_TEST_FS,"
TESTFS = TESTFS_PREFIX + "active=1,bytes=103345920"
RAW_PREFIX = "T64BENCH,FALCON_SD_RAW_READY,"
RAW = RAW_PREFIX + "lba=10000000,sectors=201848,logical_bytes=103345920,max_read_sectors=16"
DONE = "T64BENCH,SMOL_RUN_DONE,"
ROWS = 32


def parse_rows(matches, label):
    rows = [(int(n), int(token), crc.lower()) for n, token, crc in matches]
    if [r[0] for r in rows] != list(range(ROWS)) or any(not 0 <= r[1] < 32768 for r in rows):
        raise ValueError(f"{label}: expected exactly {ROWS} ordered indexed W8 vocab rows")
    return rows


def compare(sram, oracle, *, context, max_prompt, prompt_index, prompt_tokens,
            raw_sd=False):
    if not (0 <= prompt_index < 8 and 0 < prompt_tokens <= max_prompt <= context - ROWS):
        raise ValueError("configured prompt cannot fit the pinned 32-row window")
    if len(sram) != 32768 or sram[:8] != b"T64LOG01" or sram[12:16] != b"\0" * 4:
        raise ValueError("invalid T64LOG01 header or SRAM extent")
    size = int.from_bytes(sram[8:12], "big")
    # Save DMA rounds header+length up to 16 bytes; the next byte need not
    # be copied when the write length is aligned. Never parse beyond size.
    if not 0 < size < len(sram) - 16:
        raise ValueError("invalid SRAM text extent")
    payload = sram[16:16 + size]
    if not payload.endswith(b"\n") or b"\0" in payload:
        raise ValueError("truncated or invalid SRAM record")
    lines = payload.decode("utf-8").split("\n")[:-1]
    init = [i for i, row in enumerate(lines) if row.startswith(INIT_PREFIX)]
    transport = [i for i, row in enumerate(lines) if row.startswith((TESTFS_PREFIX, RAW_PREFIX))]
    expected_transport = RAW if raw_sd else TESTFS
    prompt = [i for i, row in enumerate(lines) if row.startswith(PROMPT_PREFIX)]
    terminal = [i for i, row in enumerate(lines) if row.startswith(DONE)]
    indexed = [(i, TOKEN.fullmatch(row)) for i, row in enumerate(lines) if row.startswith(TOKEN_PREFIX)]
    if (len(init) != 1 or len(transport) != 1 or lines[transport[0]] != expected_transport
            or len(terminal) != 1 or lines[terminal[0]] != DONE + "1"
            or not transport[0] < init[0] < terminal[0]
            or any(row.startswith("T64BENCH,SMOL_ERROR,") for row in lines)
            or any(not m or not init[0] < i < terminal[0] for i, m in indexed)):
        raise ValueError("expected one matching transport marker, init, and successful DONE with no SMOL errors")
    slabs = [i for i, row in enumerate(lines) if row.startswith(SLAB_PREFIX)]
    if len(slabs) != 1 or not transport[0] < slabs[0] < init[0]:
        raise ValueError("expected one W8 allocator slab span before init")
    span = SLAB.fullmatch(lines[slabs[0]])
    if not span:
        raise ValueError("malformed W8 allocator slab span")
    start, end, heap_top, stack_floor = (int(value, 16) for value in span.groups())
    if (start < 0x80000000 or start % 16 or end - start != W8_SLAB_BYTES
            or not end <= heap_top <= stack_floor or stack_floor != STACK_FLOOR):
        raise ValueError("W8 allocator slab span violates alignment, extent or stack ceiling")
    match = INIT.fullmatch(lines[init[0]])
    if not match or tuple(map(int, match.groups())) != (context, max_prompt):
        raise ValueError("SRAM init does not match the pinned run configuration")
    if (len(prompt) != 1 or not init[0] < prompt[0] < terminal[0]
            or any(i <= prompt[0] for i, _ in indexed)):
        raise ValueError("missing, duplicate or out-of-order prompt marker")
    marker = PROMPT.fullmatch(lines[prompt[0]])
    if not marker or tuple(map(int, marker.groups()[:2])) != (prompt_index, prompt_tokens):
        raise ValueError("SRAM prompt index or token count does not match the pin")
    got = parse_rows((m.groups() for _, m in indexed), "capture")
    emitted = [(i, EMIT.fullmatch(row)) for i, row in enumerate(lines)
               if row.startswith(EMIT_PREFIX)]
    ended = [i for i, row in enumerate(lines) if row.startswith(TEXT_DONE)]
    if (len(emitted) != ROWS or len(ended) != 1
            or not indexed[-1][0] < ended[0] < terminal[0]
            or lines[ended[0]] != TEXT_DONE + f"generated={ROWS},prompt_tokens={prompt_tokens}"):
        raise ValueError("expected a complete emitted-token tape and matching text completion")
    previous_crc = prompt[0]
    for (emit_line, match), (crc_line, _), (n, token, _) in zip(emitted, indexed, got):
        if (not match or tuple(map(int, match.groups())) != (n, token, prompt_tokens + n)
                or not previous_crc < emit_line < crc_line):
            raise ValueError(f"emitted token/position does not agree with CRC tape at row {n}")
        previous_crc = crc_line
    expected = [ORACLE.fullmatch(row) for row in oracle.decode("ascii").splitlines()]
    if any(m is None for m in expected):
        raise ValueError("bad host oracle row")
    want = parse_rows((m.groups() for m in expected), "host oracle")
    first = next(({"row": a[0], "actual": a, "expected": b}
                  for a, b in zip(got, want) if a != b), None)
    return {"ids_match": sum(a[1] == b[1] for a, b in zip(got, want)),
            "crc_match": sum(a[2] == b[2] for a, b in zip(got, want)),
            "first_divergence": first, "rows": ROWS,
            "prompt_marker": {"index": prompt_index, "tokens": prompt_tokens},
            "observed_init_slab": {"start": start, "end": end, "heap_top": heap_top,
                                   "stack_floor": stack_floor},
            "scope": ("raw-SD transcript parity; not proof of live origin, admission, or timing"
                      if raw_sd else "Ares TestFS; not physical SD, prompt encoding, display, or timing")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("sram", "oracle", "rom"):
        ap.add_argument("--" + name, type=Path, required=True)
        ap.add_argument("--" + name + "-sha256", required=True)
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--max-prompt", type=int, required=True)
    ap.add_argument("--prompt-index", type=int, required=True)
    ap.add_argument("--prompt-tokens", type=int, required=True)
    a = ap.parse_args()
    hashes = {}
    try:
        sram, oracle = a.sram.read_bytes(), a.oracle.read_bytes()
        with a.rom.open("rb") as rom:
            hashes["rom"] = hashlib.file_digest(rom, "sha256").hexdigest()
        hashes.update(sram=hashlib.sha256(sram).hexdigest(), oracle=hashlib.sha256(oracle).hexdigest())
        if any(h != getattr(a, name + "_sha256") for name, h in hashes.items()):
            raise ValueError("artifact hash differs from the independently supplied pin")
        result = compare(sram, oracle, context=a.context, max_prompt=a.max_prompt,
                         prompt_index=a.prompt_index, prompt_tokens=a.prompt_tokens)
    except (ValueError, OSError) as exc:
        print(f"No acceptance receipt: {exc}", file=sys.stderr)
        return 2
    result.update(sha256=hashes, context=a.context, max_prompt=a.max_prompt)
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(result["first_divergence"] is not None)


if __name__ == "__main__":
    raise SystemExit(main())
