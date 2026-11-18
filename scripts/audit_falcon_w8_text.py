#!/usr/bin/env python3
"""Bind retained full-prompt TestFS emissions to token bytes in the actual ROM."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import struct
import sys

from scripts.audit_falcon_w8_testfs import EMIT, compare
from scripts.verify_falcon_w8_rom_bank import BANK_SHA, require, verify

NAMES = ("candidate.z64", "capture.sram", "expected_32.txt")
PROMPT_RECORD = 308


def check_pieces(bank, lines, expected_prompt):
    require(len(bank) >= 256 and bank[:8] == b"T64FHW01", "invalid W8 bank header")
    version, logical, vocab = struct.unpack_from(">3I", bank, 8)
    tok, size, prompt, count, eos0, eos1 = struct.unpack_from(">6I", bank, 64)
    pool = tok + 8 + (vocab + 1) * 4
    require(version == 1 and vocab == 32768 and 256 <= tok < pool <= tok + size
            <= prompt <= prompt + count * PROMPT_RECORD <= logical <= len(bank)
            and count > 1 and eos0 < vocab and eos1 < vocab, "invalid bank table extents")
    table_vocab, pool_size = struct.unpack_from(">2I", bank, tok)
    offsets = struct.unpack_from(f">{vocab + 1}I", bank, tok + 8)
    require(table_vocab == vocab and pool + pool_size == tok + size
            and offsets[0] == 0 and offsets[-1] == pool_size
            and all(a <= b for a, b in zip(offsets, offsets[1:])), "invalid token byte table")
    rec = prompt + PROMPT_RECORD
    length, = struct.unpack_from(">I", bank, rec + 48)
    require(length == len(expected_prompt) == 14, "unexpected bank prompt length")
    ids = struct.unpack_from(f">{length}I", bank, rec + 52)
    require(list(ids) == expected_prompt and all(i < vocab for i in ids), "bank prompt IDs differ")
    label = bytes(bank[rec:rec + 48]).split(b"\0", 1)[0].decode("utf-8")
    require(f"T64BENCH,SMOL_PROMPT,index=1,tokens=14,label={label}" in lines,
            "capture prompt label differs from bank")

    output = bytearray()
    rows = 0
    for line in lines:
        m = EMIT.fullmatch(line)
        if not m:
            continue
        i = int(m[2])
        require(i < vocab, f"token ID outside bank at row {rows}")

        start, end = offsets[i:i + 2]
        require(i not in (eos0, eos1) and end - start <= 48
                and pool + start + ((end - start + 15) & ~15) <= logical,
                f"unexpected EOS or unreadable display piece at row {rows}")
        piece = bank[pool + start:pool + end]
        require(piece == bytes.fromhex(line.rsplit("=", 1)[1]), f"token bytes differ at row {rows}")
        output += piece
        rows += 1

    # Guest renders newline and printable ASCII, substituting all other bytes.
    require(rows == 32, "expected 32 checked byte pieces")
    output.decode("utf-8")  # Report UTF-8 only if this complete real fixture is valid.
    text = bytes(c if c == 10 or 32 <= c < 127 else 63 if c >= 128 else 32 for c in output)[:1023]
    return {"checked_pieces": rows, "emitted_bytes": len(output),
            "emitted_utf8_sha256": hashlib.sha256(output).hexdigest(),
            "reconstructed_guest_buffer_sha256": hashlib.sha256(text).hexdigest(),
            "guest_buffer_bytes": len(text), "guest_buffer_changed": text != output}


def audit(run_dir, receipt):
    rom, sram, oracle = (run_dir / name for name in NAMES)
    pins = receipt["sha256"]
    require(receipt["bank_sha256"] == BANK_SHA, "unexpected independent bank pin")
    sram, oracle = sram.read_bytes(), oracle.read_bytes()
    for name, data in zip(NAMES[1:], (sram, oracle)):
        require(hashlib.sha256(data).hexdigest() == pins[name], f"{name} differs from pin")
    parity = compare(sram, oracle, context=64, max_prompt=19, prompt_index=1, prompt_tokens=14)
    require(parity["first_divergence"] is None, "token IDs or CRCs diverge from C sampler")
    size = int.from_bytes(sram[8:12], "big")
    lines = sram[16:16 + size].decode("utf-8").split("\n")
    with rom.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        binding = verify(mapped)
        require(binding["rom_sha256"] == pins[NAMES[0]], "ROM differs from pin")
        start = binding["bank_rom_offset"]
        with memoryview(mapped)[start:start + binding["bank_bytes"]] as bank:
            result = check_pieces(bank, lines, receipt["prompt_ids"])
    return dict(result, bank_sha256=BANK_SHA, sha256={k: pins[k] for k in NAMES},
                scope="retained TestFS logged pieces and reconstructed guest string; not pixels, runtime encoding, raw SD or silicon")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("independent_receipt", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.run_dir, json.loads(args.independent_receipt.read_text()))
    except (ValueError, KeyError, OSError) as exc:
        print(f"No text evidence: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
